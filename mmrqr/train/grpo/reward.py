"""The GRPO reward: cosine gain of the rewrite over the original query against the accepted answer.

    r(q') = cos(E(q'), E(d+)) - cos(E(q), E(d+))

with E a frozen text embedder (Qwen3-Embedding-0.6B; `mmrqr.common.embedding.Qwen3Embedder`), q the original
query (question text + image captions), d+ the accepted answer. This is RQR's reward with our retriever family's
embedder. The answer and original-query embeddings never change, so they are computed once (`precompute`) and
cached; a training step only embeds the rollouts.

`score="append"` embeds "original query + rewrite" instead of the rewrite alone (the safer mode on MRMR design).

`score="retrieval"` (docs/retrieval_reward.md) ranks instead of measuring closeness: the accepted answer is ranked
among every accepted answer of the same StackExchange site under E, and the reward is f(rank(q')) - f(rank(q)) with
f = `rank_fn` (mrr: 1/rank; ndcg10: 1/log2(rank+1) up to rank 10; recall@k: 1 if rank <= k). Runs 4, 7 and 8 showed
the cosine gain can rise while MRMR falls because a rewrite can sit *near* its answer without carrying the terms that
*distinguish* it from the site's other answers; a rank pays for exactly those terms. The site pools are the answer
embeddings `precompute` already has, grouped by `site` (a dataset column, like `example_id`).

`length_penalty` subtracts up to that much from a rollout that fills the completion budget: penalty =
length_penalty * clip((tokens - length_free_tokens) / (max_completion_tokens - length_free_tokens), 0, 1). The second
run's rollouts raced to the 500-token cap around step 50 (84% clipped), so length is the first thing shaped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

log = logging.getLogger(__name__)

SCORE_MODES = ("rewrite", "append", "retrieval")
RANK_FNS = ("mrr", "ndcg10")  # plus "recall@<k>"


def rank_score(rank: int, rank_fn: str) -> float:
    """f(rank) for the retrieval reward; rank is 1-based."""
    if rank_fn == "mrr":
        return 1.0 / rank
    if rank_fn == "ndcg10":
        return float(1.0 / np.log2(rank + 1)) if rank <= 10 else 0.0
    if rank_fn.startswith("recall@"):
        return 1.0 if rank <= int(rank_fn.split("@", 1)[1]) else 0.0
    raise ValueError(f"rank_fn must be one of {RANK_FNS} or recall@<k>, got {rank_fn!r}")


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
        rank_fn: str = "mrr",
    ):
        if score not in SCORE_MODES:
            raise ValueError(f"score must be one of {SCORE_MODES}, got {score!r}")
        rank_score(1, rank_fn)  # validates rank_fn
        if length_penalty < 0 or not 0 <= length_free_tokens < max_completion_tokens:
            raise ValueError("length_penalty must be >= 0 and 0 <= length_free_tokens < max_completion_tokens")
        self.embedder = embedder
        self.instruction = instruction
        self.score = score
        self.empty_reward = empty_completion_reward
        self.length_penalty = length_penalty
        self.length_free_tokens = length_free_tokens
        self.max_completion_tokens = max_completion_tokens
        self.rank_fn = rank_fn
        self.answer_emb: dict[str, np.ndarray] = {}
        self.base_cos: dict[str, float] = {}      # cosine modes: cos(original query, answer); retrieval: f(rank(original query))
        self.site_of: dict[str, str] = {}         # retrieval: example_id -> site, the pool the example is ranked in
        self._pools: dict[str, tuple[list[str], np.ndarray]] = {}   # site -> (example ids, stacked answer embeddings)

    # ----------------------------------------------------------------- targets

    def precompute(self, examples: Iterable[dict], cache: Path | None = None) -> int:
        """Embed each example's answer and original query once; cache to an .npz keyed by example_id."""
        examples = [e for e in examples if e["example_id"] not in self.answer_emb]
        if cache and cache.exists():
            # Read each array once: an NpzFile re-reads the whole array on every `z[key]`, and a row view keeps
            # that copy alive, so indexing inside the loop grew by ~150 MB per example and OOM-killed the run.
            with np.load(cache, allow_pickle=False) as z:
                ids, answer_emb, base_cos = z["ids"], z["answer_emb"], z["base_cos"]
                sites = z["site"] if "site" in z.files else None
                cached_mode = str(z["score"]) if "score" in z.files else "cosine"
                cached_rank_fn = str(z["rank_fn"]) if "rank_fn" in z.files else None
            if (cached_mode == "retrieval") != (self.score == "retrieval"):
                raise ValueError(f"{cache} holds {cached_mode} targets but the reward is {self.score}: use another run name")
            if self.score == "retrieval" and cached_rank_fn not in (None, self.rank_fn):
                raise ValueError(f"{cache} holds base scores for rank_fn={cached_rank_fn!r} but the reward uses {self.rank_fn!r}: use another run name")
            for i, (eid, a, c) in enumerate(zip(ids, answer_emb, base_cos)):
                self.answer_emb[str(eid)] = a
                self.base_cos[str(eid)] = float(c)
                if sites is not None:
                    self.site_of[str(eid)] = str(sites[i])
            self._pools.clear()
            examples = [e for e in examples if e["example_id"] not in self.answer_emb]
            log.info("reward targets: %d loaded from %s, %d to compute", len(ids), cache, len(examples))
        if examples:
            answers = self.embedder.encode_docs([e["answer"] for e in examples])
            originals = self.embedder.encode_queries([e["original_query"] for e in examples], self.instruction)
            for e, a in zip(examples, answers):
                self.answer_emb[e["example_id"]] = a
                self.site_of[e["example_id"]] = str(e.get("site") or "")
            self._pools.clear()
            if self.score == "retrieval":
                self._query_emb = getattr(self, "_query_emb", {})
                for e, o in zip(examples, originals):
                    self._query_emb[e["example_id"]] = o
                # pools grew: every earlier example of a grown site is re-ranked (its query embedding was kept)
                grown = {str(e.get("site") or "") for e in examples}
                new_ids = {e["example_id"] for e in examples}
                for i, s_ in self.site_of.items():
                    if s_ in grown and i not in new_ids and i in self._query_emb:
                        self.base_cos[i] = self.rank_score_of(i, self._query_emb[i])
            if self.score == "retrieval":
                # ranks need every answer of the site in place, so the base scores come after the loop above; and the
                # pools of the sites that just grew changed the ranks of the examples already scored, so those are
                # recomputed too (one query embedding each; cheap next to the answer embeddings)
                for e, o in zip(examples, originals):
                    self.base_cos[e["example_id"]] = self.rank_score_of(e["example_id"], o)
            else:
                for e, a, o in zip(examples, answers, originals):
                    self.base_cos[e["example_id"]] = float(a @ o)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                ids = list(self.answer_emb)
                np.savez(cache, ids=np.array(ids), answer_emb=np.stack([self.answer_emb[i] for i in ids]),
                         base_cos=np.array([self.base_cos[i] for i in ids], dtype=np.float32),
                         site=np.array([self.site_of.get(i, "") for i in ids]),
                         score=np.array("retrieval" if self.score == "retrieval" else "cosine"),
                         rank_fn=np.array(self.rank_fn))
        return len(examples)

    # ----------------------------------------------------------------- retrieval: site pools and ranks

    def pool(self, site: str) -> tuple[list[str], np.ndarray]:
        """(example ids, answer matrix) of every answer from `site`; an unknown or empty site falls back to all
        answers (the global pool is easier than the site's own, so this is logged)."""
        if site not in self._pools:
            ids = [i for i, s in self.site_of.items() if s == site] if site else []
            if not ids:
                log.warning("retrieval reward: no answer pool for site %r, ranking against all %d answers", site, len(self.answer_emb))
                ids = list(self.answer_emb)
            self._pools[site] = (ids, np.stack([self.answer_emb[i] for i in ids]))
        return self._pools[site]

    def rank_of(self, example_id: str, query_vec: np.ndarray) -> int:
        """1 + the number of other answers of the example's site that score at least as high as its own answer."""
        ids, matrix = self.pool(self.site_of.get(example_id, ""))
        gold = float(self.answer_emb[example_id] @ query_vec)
        scores = matrix @ query_vec
        others = np.array([i != example_id for i in ids])
        return 1 + int(np.count_nonzero(scores[others] >= gold))

    def rank_score_of(self, example_id: str, query_vec: np.ndarray) -> float:
        return rank_score(self.rank_of(example_id, query_vec), self.rank_fn)

    # ----------------------------------------------------------------- reward

    def length_penalties(self, completion_ids) -> list[float]:
        """Per-rollout penalty from its token count (TRL passes `completion_ids`, one list of ids per completion)."""
        if not self.length_penalty or completion_ids is None:
            return [0.0] * (len(completion_ids) if completion_ids is not None else 0)
        span = self.max_completion_tokens - self.length_free_tokens
        return [self.length_penalty * min(1.0, max(0.0, (len(ids) - self.length_free_tokens) / span))
                for ids in completion_ids]

    def __call__(self, completions, example_id, original_query, answer, completion_ids=None, site=None, **kwargs) -> list[float]:
        missing = [e for e in set(example_id) if e not in self.answer_emb]
        if missing:  # targets not precomputed for these (e.g. eval set): do it now, no cache
            idx = {e: i for i, e in enumerate(example_id)}
            self.precompute([{"example_id": e, "original_query": original_query[idx[e]], "answer": answer[idx[e]],
                              "site": site[idx[e]] if site is not None else ""} for e in missing])
        texts = [completion_text(c).strip() for c in completions]
        if self.score == "append":
            queries = [f"{o.strip()}\n{t}" if t else "" for o, t in zip(original_query, texts)]
        else:
            queries = texts
        rewards = [self.empty_reward] * len(texts)
        todo = [i for i, q in enumerate(queries) if q]
        ranks: list[int] = []
        if todo:
            vecs = self.embedder.encode_queries([queries[i] for i in todo], self.instruction)
            for i, v in zip(todo, vecs):
                eid = example_id[i]
                if self.score == "retrieval":
                    rank = self.rank_of(eid, v)
                    ranks.append(rank)
                    rewards[i] = rank_score(rank, self.rank_fn) - self.base_cos[eid]
                else:
                    rewards[i] = float(self.answer_emb[eid] @ v) - self.base_cos[eid]
        penalties = self.length_penalties(completion_ids) if self.length_penalty else []
        log_metric = kwargs.get("log_metric")
        if callable(log_metric) and todo:
            tag = "rank_score" if self.score == "retrieval" else "cos"
            log_metric(f"reward/base_{tag}", float(np.mean([self.base_cos[example_id[i]] for i in todo])))
            log_metric(f"reward/rewrite_{tag}", float(np.mean([rewards[i] + self.base_cos[example_id[i]] for i in todo])))
            if ranks:
                log_metric("reward/rewrite_rank", float(np.mean(ranks)))
                log_metric("reward/rewrite_top1", float(np.mean([r == 1 for r in ranks])))
            log_metric("reward/empty_frac", 1.0 - len(todo) / len(texts))
            if penalties:
                log_metric("reward/length_penalty", float(np.mean([penalties[i] for i in todo])))
        for i in todo:  # empty completions keep their fixed reward
            if penalties:
                rewards[i] -= penalties[i]
        return rewards
