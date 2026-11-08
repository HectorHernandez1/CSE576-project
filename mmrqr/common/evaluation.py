"""Retrieval metrics (nDCG@10, Recall@100) with pytrec_eval, plus TREC run-file IO and per-category means."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import pytrec_eval

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]

# our metric names -> pytrec_eval measure strings
MEASURES = {
    "ndcg_cut_10": "ndcg_cut.10",
    "recall_100": "recall.100",
}


def load_qrels(path: str | Path) -> Qrels:
    qrels: Qrels = defaultdict(dict)
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    return dict(qrels)


def write_qrels(qrels: Iterable[tuple[str, str, int]], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["query-id", "corpus-id", "score"])
        for qid, did, score in qrels:
            w.writerow([qid, did, score])


def write_run(run: Run, path: str | Path, tag: str = "mmrqr") -> None:
    """TREC format: qid Q0 docid rank score tag."""
    with open(path, "w") as f:
        for qid, docs in run.items():
            for rank, (did, score) in enumerate(sorted(docs.items(), key=lambda x: -x[1]), start=1):
                f.write(f"{qid} Q0 {did} {rank} {score:.6f} {tag}\n")


def read_run(path: str | Path) -> Run:
    run: Run = defaultdict(dict)
    with open(path) as f:
        for line in f:
            qid, _, did, _, score, _ = line.split()
            run[qid][did] = float(score)
    return dict(run)


def evaluate(run: Run, qrels: Qrels, metrics: Iterable[str] = MEASURES) -> dict[str, dict[str, float]]:
    """Per-query metric values, restricted to queries that appear in qrels (MTEB convention)."""
    measures = {MEASURES[m] for m in metrics}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, measures)
    scored = evaluator.evaluate({q: d for q, d in run.items() if q in qrels})
    # queries in qrels but missing from the run count as zero
    for qid in qrels:
        scored.setdefault(qid, {m: 0.0 for m in metrics})
    return scored


def mean_by_category(
    per_query: Mapping[str, Mapping[str, float]],
    categories: Mapping[str, str] | None = None,
) -> dict[str, dict[str, float]]:
    """Mean of each metric overall ('all') and per category (if given)."""
    groups: dict[str, list[Mapping[str, float]]] = defaultdict(list)
    for qid, vals in per_query.items():
        groups["all"].append(vals)
        if categories and qid in categories:
            groups[categories[qid]].append(vals)
    out: dict[str, dict[str, float]] = {}
    for cat, rows in groups.items():
        keys = sorted({k for r in rows for k in r})
        out[cat] = {k: sum(r.get(k, 0.0) for r in rows) / len(rows) for k in keys}
        out[cat]["n_queries"] = len(rows)
    return out


def spearman(x, y) -> float:
    """Spearman rank correlation of two equal-length sequences (nan when either is constant or shorter than 3)."""
    import numpy as np

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def rank_ndcg(rank: int, k: int = 10) -> float:
    """nDCG@k of a ranking with one relevant document at 1-based `rank` (the ideal DCG is 1)."""
    import math

    return 1.0 / math.log2(rank + 1) if 1 <= rank <= k else 0.0


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
