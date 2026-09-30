#!/usr/bin/env python
"""Cross-check our nDCG@10 / Recall@100 against the official MRMR evaluator (an MTEB fork).

Self-contained on purpose: run it with a venv that has the fork installed
(`pip install -e <clone of github.com/rebeccaz4/MRMR>`), not with this project's venv.

    <fork-venv>/bin/python scripts/eval/crosscheck_mteb.py \
        --run results/Qwen2-VL-2B-Instruct/theorem/dense-Qwen3-Embedding-0.6B/run.trec \
        --qrels data/mrmr/theorem/qrels.tsv \
        --metrics results/Qwen2-VL-2B-Instruct/theorem/dense-Qwen3-Embedding-0.6B/metrics.json

Exit status 0 when both numbers agree to 4 decimals, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict


def read_run(path: str) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = defaultdict(dict)
    with open(path) as f:
        for line in f:
            qid, _, did, _, score, _ = line.split()
            run[qid][did] = float(score)
    return dict(run)


def read_qrels(path: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    return dict(qrels)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--qrels", required=True)
    p.add_argument("--metrics", required=True, help="our metrics.json for the same run")
    p.add_argument("--tol", type=float, default=1e-4)
    args = p.parse_args()

    from mteb.evaluation.evaluators.RetrievalEvaluator import RetrievalEvaluator

    run = read_run(args.run)
    qrels = read_qrels(args.qrels)
    # restrict qrels to evaluated queries (a --limit run evaluates a subset)
    qrels = {q: d for q, d in qrels.items() if q in run}
    ndcg, _map, recall, precision, *_ = RetrievalEvaluator.evaluate(qrels, run, k_values=[10, 100])
    ours = json.load(open(args.metrics))["by_category"]["all"]

    rows = [
        ("nDCG@10", ndcg["NDCG@10"], ours["ndcg_cut_10"]),
        ("Recall@100", recall["Recall@100"], ours["recall_100"]),
    ]
    ok = True
    print(f"{'metric':12s} {'official':>10s} {'ours':>10s} {'diff':>10s}")
    for name, official, mine in rows:
        diff = abs(official - mine)
        ok &= diff <= args.tol
        print(f"{name:12s} {official:10.5f} {mine:10.5f} {diff:10.2e}")
    print("MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
