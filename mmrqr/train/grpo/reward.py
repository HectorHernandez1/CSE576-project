"""The GRPO reward: cosine gain of the rewrite over the original query against the accepted answer.

    r(q') = cos(E(q'), E(d+)) - cos(E(q), E(d+))

with E a frozen text embedder (Qwen3-Embedding-0.6B; `mmrqr.common.embedding.Qwen3Embedder`), q the original
query (question text + image captions), d+ the accepted answer. This is RQR's reward with our retriever family's
embedder. The answer and original-query embeddings never change, so they are computed once (`precompute`) and
cached; a training step only embeds the rollouts.

`score="append"` embeds "original query + rewrite" instead of the rewrite alone (the safer mode on MRMR design).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

log = logging.getLogger(__name__)

SCORE_MODES = ("rewrite", "append")


class Embedder(Protocol):
    def encode_queries(self, texts: list[str], instruction: str, show_progress: bool = False) -> np.ndarray: ...
    def encode_docs(self, texts: list[str], show_progress: bool = True) -> np.ndarray: ...


def completion_text(completion) -> str:
    """TRL passes a string, or for conversational prompts [{"role": "assistant", "content": ...}]."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            c = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            if isinstance(c, list):  # structured content blocks
                c = " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            parts.append(c or "")
        return "\n".join(parts)
    return str(completion)


class EmbeddingReward:
    """Callable in the shape TRL expects: reward_func(completions, **dataset_columns) -> list[float]."""

    __name__ = "embedding_gain"

    def __init__(
        self,
        embedder: Embedder,
        instruction: str,
        score: str = "rewrite",
        empty_completion_reward: float = -1.0,
    ):
        if score not in SCORE_MODES:
            raise ValueError(f"score must be one of {SCORE_MODES}, got {score!r}")
        self.embedder = embedder
        self.instruction = instruction
        self.score = score
        self.empty_reward = empty_completion_reward
        self.answer_emb: dict[str, np.ndarray] = {}
        self.base_cos: dict[str, float] = {}

    # ----------------------------------------------------------------- targets

    def precompute(self, examples: Iterable[dict], cache: Path | None = None) -> int:
        """Embed each example's answer and original query once; cache to an .npz keyed by example_id."""
        examples = [e for e in examples if e["example_id"] not in self.answer_emb]
        if cache and cache.exists():
            # Read each array once: an NpzFile re-reads the whole array on every `z[key]`, and a row view keeps
            # that copy alive, so indexing inside the loop grew by ~150 MB per example and OOM-killed the run.
            with np.load(cache, allow_pickle=False) as z:
                ids, answer_emb, base_cos = z["ids"], z["answer_emb"], z["base_cos"]
            for eid, a, c in zip(ids, answer_emb, base_cos):
                self.answer_emb[str(eid)] = a
                self.base_cos[str(eid)] = float(c)
            examples = [e for e in examples if e["example_id"] not in self.answer_emb]
            log.info("reward targets: %d loaded from %s, %d to compute", len(ids), cache, len(examples))
        if examples:
            answers = self.embedder.encode_docs([e["answer"] for e in examples])
            originals = self.embedder.encode_queries([e["original_query"] for e in examples], self.instruction)
            for e, a, o in zip(examples, answers, originals):
                self.answer_emb[e["example_id"]] = a
                self.base_cos[e["example_id"]] = float(a @ o)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                ids = list(self.answer_emb)
                np.savez(cache, ids=np.array(ids), answer_emb=np.stack([self.answer_emb[i] for i in ids]),
                         base_cos=np.array([self.base_cos[i] for i in ids], dtype=np.float32))
        return len(examples)

    # ----------------------------------------------------------------- reward

    def __call__(self, completions, example_id, original_query, answer, **kwargs) -> list[float]:
        missing = [e for e in set(example_id) if e not in self.answer_emb]
        if missing:  # targets not precomputed for these (e.g. eval set): do it now, no cache
            idx = {e: i for i, e in enumerate(example_id)}
            self.precompute([{"example_id": e, "original_query": original_query[idx[e]], "answer": answer[idx[e]]}
                             for e in missing])
        texts = [completion_text(c).strip() for c in completions]
        if self.score == "append":
            queries = [f"{o.strip()}\n{t}" if t else "" for o, t in zip(original_query, texts)]
        else:
            queries = texts
        rewards = [self.empty_reward] * len(texts)
        todo = [i for i, q in enumerate(queries) if q]
        if todo:
            vecs = self.embedder.encode_queries([queries[i] for i in todo], self.instruction)
            for i, v in zip(todo, vecs):
                eid = example_id[i]
                rewards[i] = float(self.answer_emb[eid] @ v) - self.base_cos[eid]
        log_metric = kwargs.get("log_metric")
        if callable(log_metric) and todo:
            log_metric("reward/base_cos", float(np.mean([self.base_cos[example_id[i]] for i in todo])))
            log_metric("reward/rewrite_cos", float(np.mean([rewards[i] + self.base_cos[example_id[i]] for i in todo])))
            log_metric("reward/empty_frac", 1.0 - len(todo) / len(texts))
        return rewards
