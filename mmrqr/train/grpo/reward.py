"""The GRPO reward: cosine gain of the rewrite over the original query against the accepted answer.

    r(q') = cos(E(q'), E(d+)) - cos(E(q), E(d+))

with E a frozen text embedder (Qwen3-Embedding-0.6B; `mmrqr.common.embedding.Qwen3Embedder`), q the original
query (question text + image captions), d+ the accepted answer. This is RQR's reward with our retriever family's
embedder. The answer and original-query embeddings never change, so they are computed once (`precompute`) and
cached; a training step only embeds the rollouts.

`score="append"` embeds "original query + rewrite" instead of the rewrite alone (the safer mode on MRMR design).

`completion_part="answer"` (with the `think_answer` prompt variant) embeds only the text inside the completion's
`<answer> … </answer>` tags, so the model's thinking stays out of the query; a completion without a closed pair is
scored as empty (`empty_completion_reward`), which is the format penalty, and `reward/empty_frac` counts those.

`length_penalty` subtracts up to that much from a rollout that fills the completion budget: penalty =
length_penalty * clip((tokens - length_free_tokens) / (max_completion_tokens - length_free_tokens), 0, 1). The second
run's rollouts raced to the 500-token cap around step 50 (84% clipped), so length is the first thing shaped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from ...common.answer_tags import PARTS, completion_part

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
        length_penalty: float = 0.0,
        length_free_tokens: int = 0,
        max_completion_tokens: int = 500,
        completion_part: str = "whole",
    ):
        if score not in SCORE_MODES:
            raise ValueError(f"score must be one of {SCORE_MODES}, got {score!r}")
        if completion_part not in PARTS:
            raise ValueError(f"completion_part must be one of {PARTS}, got {completion_part!r}")
        if length_penalty < 0 or not 0 <= length_free_tokens < max_completion_tokens:
            raise ValueError("length_penalty must be >= 0 and 0 <= length_free_tokens < max_completion_tokens")
        self.embedder = embedder
        self.instruction = instruction
        self.score = score
        self.completion_part = completion_part
        self.empty_reward = empty_completion_reward
        self.length_penalty = length_penalty
        self.length_free_tokens = length_free_tokens
        self.max_completion_tokens = max_completion_tokens
        self.answer_emb: dict[str, np.ndarray] = {}
        self.base_cos: dict[str, float] = {}

    # ----------------------------------------------------------------- targets

    def precompute(self, examples: Iterable[dict], cache: Path | None = None, tag: str | None = None) -> int:
        """Embed each example's answer and original query once; cache to an .npz keyed by example_id.

        `tag` names the embedder the targets came from; a cache written under another tag is refused (an 8B cache
        read by a 0.6B run, or the other way round, would score every rollout against the wrong vectors).
        """
        examples = [e for e in examples if e["example_id"] not in self.answer_emb]
        if cache and cache.exists():
            # Read each array once: an NpzFile re-reads the whole array on every `z[key]`, and a row view keeps
            # that copy alive, so indexing inside the loop grew by ~150 MB per example and OOM-killed the run.
            with np.load(cache, allow_pickle=False) as z:
                ids, answer_emb, base_cos = z["ids"], z["answer_emb"], z["base_cos"]
                try:
                    cached_tag = str(z["embedder"]) or None
                except KeyError:          # a cache written before targets were tagged
                    cached_tag = None
            if tag is not None and cached_tag is not None and cached_tag != tag:
                raise ValueError(f"{cache} holds targets from {cached_tag}, this run's reward embedder is {tag}")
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
                         base_cos=np.array([self.base_cos[i] for i in ids], dtype=np.float32),
                         embedder=np.array(tag or ""))
        return len(examples)

    # ----------------------------------------------------------------- reward

    def length_penalties(self, completion_ids) -> list[float]:
        """Per-rollout penalty from its token count (TRL passes `completion_ids`, one list of ids per completion)."""
        if not self.length_penalty or completion_ids is None:
            return [0.0] * (len(completion_ids) if completion_ids is not None else 0)
        span = self.max_completion_tokens - self.length_free_tokens
        return [self.length_penalty * min(1.0, max(0.0, (len(ids) - self.length_free_tokens) / span))
                for ids in completion_ids]

    def __call__(self, completions, example_id, original_query, answer, completion_ids=None, **kwargs) -> list[float]:
        missing = [e for e in set(example_id) if e not in self.answer_emb]
        if missing:  # targets not precomputed for these (e.g. eval set): do it now, no cache
            idx = {e: i for i, e in enumerate(example_id)}
            self.precompute([{"example_id": e, "original_query": original_query[idx[e]], "answer": answer[idx[e]]}
                             for e in missing])
        texts = [completion_text(c).strip() for c in completions]
        if self.completion_part != "whole":   # the answer part only; a malformed completion becomes empty
            texts = [completion_part(t, self.completion_part) or "" for t in texts]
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
        penalties = self.length_penalties(completion_ids) if self.length_penalty else []
        log_metric = kwargs.get("log_metric")
        if callable(log_metric) and todo:
            log_metric("reward/base_cos", float(np.mean([self.base_cos[example_id[i]] for i in todo])))
            log_metric("reward/rewrite_cos", float(np.mean([rewards[i] + self.base_cos[example_id[i]] for i in todo])))
            log_metric("reward/empty_frac", 1.0 - len(todo) / len(texts))
            if penalties:
                log_metric("reward/length_penalty", float(np.mean([penalties[i] for i in todo])))
        for i in todo:  # empty completions keep their fixed reward
            if penalties:
                rewards[i] -= penalties[i]
        return rewards
