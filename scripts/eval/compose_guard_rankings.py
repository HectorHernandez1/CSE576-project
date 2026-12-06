#!/usr/bin/env python
"""CPU-only guard ablations: select original or rewrite rankings without re-embedding.

TREC rank fields are authoritative. Output scores are strictly descending rank
surrogates, not embedding similarities, so six-decimal similarity ties cannot
change the order during evaluation. Original source files remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from mmrqr.rewrite.anchor_analysis import analyze_snapshot
from mmrqr.rewrite.anchor_guard import AnchorSet, GUARD_CHECKS, guard_rewrite

METRICS = ("ndcg_cut_10", "recall_100")


def read_rankings(path: Path, expected: set[str], k: int) -> dict[str, list[str]]:
    """Validate complete rankings; preserve explicit ranks rather than rounded scores."""
    rows: dict[str, dict[int, tuple[str, float]]] = {}
    documents: dict[str, set[str]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"{path}:{number}: expected six TREC fields")
        qid, _, doc, rank_text, score_text, _ = fields
        rank, score = int(rank_text), float(score_text)
        if qid not in expected or not math.isfinite(score) or not 1 <= rank <= k:
            raise ValueError(f"{path}:{number}: invalid query, rank or score")
        if rank in rows.setdefault(qid, {}) or doc in documents.setdefault(qid, set()):
            raise ValueError(f"{path}:{number}: duplicate rank or document")
        rows[qid][rank] = (doc, score)
        documents[qid].add(doc)
    if set(rows) != expected:
        raise ValueError(f"{path}: query coverage mismatch")
    result = {}
    for qid, values in rows.items():
        if set(values) != set(range(1, k + 1)):
            raise ValueError(f"{path}: incomplete ranking for query {qid}")
        ordered = [values[i] for i in range(1, k + 1)]
        if any(left[1] < right[1] for left, right in zip(ordered, ordered[1:])):
            raise ValueError(f"{path}: scores increase down the ranking for query {qid}")
        result[qid] = [doc for doc, _ in ordered]
    return result


def rank_scores(rankings: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    return {qid: {doc: float(len(docs) - i) for i, doc in enumerate(docs)}
            for qid, docs in rankings.items()}


def select_rankings(snapshot: dict, label: str, checks: str, original: dict, rewrite: dict) -> tuple[dict, dict]:
    """Decisions depend only on frozen query text/anchors, never relevance or scores."""
    if checks not in GUARD_CHECKS:
        raise ValueError(f"unknown guard checks: {checks}")
    cases = snapshot["cases"]
    expected = {str(case["query_id"]) for case in cases}
    if len(expected) != len(cases) or set(original) != expected or set(rewrite) != expected:
        raise ValueError("ranking/query coverage mismatch")
    selected, decisions = {}, {}
    for case in cases:
        qid = str(case["query_id"])
        anchors = AnchorSet(**{key: tuple(value) for key, value in case["anchors"].items()})
        decision = guard_rewrite(case["original"], case["rewrites"][label]["text"], anchors,
                                 snapshot["settings"]["max_edit_ratio"], checks=checks)
        accepted = decision.reason == "kept_rewrite"
        selected[qid] = list(rewrite[qid] if accepted else original[qid])
        decisions[qid] = {"source": "rewrite" if accepted else "original", "reason": decision.reason,
                          "edit_ratio": decision.edit_ratio,
                          "missing_anchors": [{"kind": kind, "value": value}
                                              for kind, value in decision.missing_anchors]}
    return selected, decisions


def verify_source(saved: dict, rescored: dict, expected: set[str]) -> None:
    if set(saved["per_query"]) != expected or set(rescored) != expected:
        raise ValueError("source metrics/query coverage mismatch")
    for qid in expected:
        for metric in METRICS:
            value = float(saved["per_query"][qid][metric])
            if not math.isfinite(value) or not 0 <= value <= 1 or not math.isclose(
                value, float(rescored[qid][metric]), abs_tol=1e-12, rel_tol=0
            ):
                raise ValueError(f"source rank/metric mismatch: query {qid}, {metric}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--candidate", required=True, help="label inside the frozen snapshot")
    p.add_argument("--original-run", required=True, type=Path)
    p.add_argument("--rewrite-run", required=True, type=Path)
    p.add_argument("--original-metrics", required=True, type=Path)
    p.add_argument("--rewrite-metrics", required=True, type=Path)
    p.add_argument("--qrels", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args()
    try:
        if args.out_dir.exists():
            raise FileExistsError("output already exists; choose a new directory")
        snapshot = json.loads(args.snapshot.read_text())
        analysis = analyze_snapshot(snapshot)  # Validates hashes, joins and frozen settings.
        if args.candidate not in analysis["candidates"]:
            raise ValueError("candidate is absent from the frozen snapshot")
        expected = {str(case["query_id"]) for case in snapshot["cases"]}
        baseline, candidate = [json.loads(path.read_text()) for path in (args.original_metrics, args.rewrite_metrics)]
        for key in ("subset", "retriever", "k"):
            if baseline[key] != candidate[key]:
                raise ValueError(f"mismatched source {key}")
        if baseline["subset"] != snapshot["subset"] or baseline.get("rewrite_mode") is not None:
            raise ValueError("invalid original-query baseline")
        if candidate.get("guardrail", {}).get("checks") != "none":
            raise ValueError("rewrite source must be the unchecked condition")
        k = baseline["k"]
        if type(k) is not int or k <= 0:
            raise ValueError("invalid source cutoff")
        original, rewrite = [read_rankings(path, expected, k) for path in (args.original_run, args.rewrite_run)]
        # Reuse the repository's metric implementation; no model/index imports.
        from mmrqr.common.evaluation import evaluate, load_qrels, mean_by_category, save_json, write_run
        qrels = load_qrels(args.qrels)
        if not expected <= qrels.keys():
            raise ValueError("relevance labels do not cover every requested query")
        qrels = {qid: qrels[qid] for qid in sorted(expected)}
        categories = {qid: snapshot["subset"] for qid in expected}
        base_scores = evaluate(rank_scores(original), qrels, METRICS)
        rewrite_scores = evaluate(rank_scores(rewrite), qrels, METRICS)
        verify_source(baseline, base_scores, expected)
        verify_source(candidate, rewrite_scores, expected)
        inputs = {name: {"path": str(getattr(args, name)), "sha256": hashlib.sha256(
                  getattr(args, name).read_bytes()).hexdigest()} for name in (
                  "snapshot", "original_run", "rewrite_run", "original_metrics", "rewrite_metrics", "qrels")}
        outputs = {}
        for checks in GUARD_CHECKS:
            selected, decisions = select_rankings(snapshot, args.candidate, checks, original, rewrite)
            scored = evaluate(rank_scores(selected), qrels, METRICS)
            expected_scores = {qid: rewrite_scores[qid] if d["source"] == "rewrite" else base_scores[qid]
                               for qid, d in decisions.items()}
            verify_source({"per_query": expected_scores}, scored, expected)
            counts = Counter(d["reason"] for d in decisions.values())
            outputs[checks] = (selected, dict(subset=baseline["subset"], retriever=baseline["retriever"], k=k,
                rewrite_mode="guarded", rewrite_part="whole", candidate=args.candidate,
                evaluation_method="fixed_source_rankings", score_semantics="strictly descending rank surrogates",
                by_category=mean_by_category(scored, categories), per_query=scored,
                guardrail=dict(checks=checks, n_queries=len(expected), rewrites_used=counts["kept_rewrite"],
                    missing_rewrite_fallbacks=counts["missing_rewrite"], anchor_fallbacks=counts["missing_anchor"],
                    edit_limit_fallbacks=counts["edit_limit"], max_edit_ratio=snapshot["settings"]["max_edit_ratio"],
                    decisions=decisions)))
        # Write only after all input and all-condition score checks pass.
        args.out_dir.mkdir(parents=True)
        save_json(dict(inputs=inputs, source_commit=snapshot.get("source_commit"),
                       verified_source_queries=len(expected), candidate=args.candidate,
                       composer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), args.out_dir / "provenance.json")
        save_json(dict(subset=baseline["subset"], retriever=baseline["retriever"], k=k, rewrite_mode=None,
                       evaluation_method="fixed_source_rankings", by_category=mean_by_category(base_scores, categories),
                       per_query=base_scores), args.out_dir / "original.metrics.json")
        for checks, (selected, result) in outputs.items():
            folder = args.out_dir / checks
            folder.mkdir()
            write_run(rank_scores(selected), folder / "run.trec", "fixed_guard")
            save_json(result, folder / "metrics.json")
            print(f"{checks}: accepted {result['guardrail']['rewrites_used']}/{len(expected)}; "
                  f"nDCG@10={result['by_category']['all']['ndcg_cut_10']:.6f}")
        print(f"Verified both source evaluations for {len(expected)} queries; saved {args.out_dir}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
