#!/usr/bin/env python
"""Compare the same MRMR queries and report paper-style retrieval harm."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def read_metrics(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare(original: dict, candidate: dict) -> tuple[float, float, float, float | None]:
    for key in ("subset", "retriever", "k"):
        if candidate[key] != original[key]:
            raise ValueError(f"mismatched {key}: {original[key]!r} versus {candidate[key]!r}")
    baseline, output = original["per_query"], candidate["per_query"]
    if not baseline or set(baseline) != set(output):
        raise ValueError("metrics must cover the same nonempty set of query IDs")
    n = len(baseline)
    ndcg = [float(row["ndcg_cut_10"]) for row in output.values()]
    recall = [float(row["recall_100"]) for row in output.values()]
    differences = [baseline[q]["ndcg_cut_10"] - output[q]["ndcg_cut_10"] for q in baseline]
    # A loss exactly equal to 0.05 is outside the paper's strict harm criterion.
    harm = sum(d > 0.05 and not math.isclose(d, 0.05, abs_tol=1e-12, rel_tol=0) for d in differences) / n
    guard = candidate.get("guardrail")
    coverage = guard["rewrites_used"] / guard["n_queries"] if guard else None
    return statistics.mean(ndcg), statistics.mean(recall), harm, coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, help="no-rewrite metrics.json")
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("LABEL", "METRICS"))
    args = parser.parse_args()
    original = read_metrics(args.original)
    if original.get("rewrite_mode") is not None:
        parser.error("--original must be the original-query evaluation")
    print("Scores are on the 0–1 scale; harm = nDCG@10 drop greater than 0.05 versus original.")
    print(f"{'mode':<20} {'nDCG@10':>9} {'Recall@100':>11} {'harm %':>9} {'accepted %':>12}")
    for label, candidate in [("original", original), *((name, read_metrics(path)) for name, path in args.candidate)]:
        ndcg, recall, harm, coverage = compare(original, candidate)
        coverage_label = f"{coverage * 100:.1f}" if coverage is not None else "-"
        print(f"{label:<20} {ndcg:>9.4f} {recall:>11.4f} {harm * 100:>9.1f} {coverage_label:>12}")


if __name__ == "__main__":
    main()
