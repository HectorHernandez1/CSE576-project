#!/usr/bin/env python
"""Analyze frozen guard inputs on CPU; do not regenerate rewrites or score retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mmrqr.rewrite.anchor_analysis import analyze_snapshot, select_examples, verify_evaluation


def markdown(result: dict, examples: list[dict]) -> str:
    lines = [
        "# Evidence-anchor rejection analysis", "",
        f"Subset: {result['subset']}; queries: {result['n_queries']}.",
        "This is a post-hoc audit of fixed outputs, not a new retrieval experiment.", "",
        "## Independent failures", "",
        "The production guard reports missing anchors before excessive editing. These columns count both checks independently.", "",
        "| Candidate | Both fail | Anchors only | Edit only | Pass both | No rewrite | Length floor fails | At model-token cap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, candidate in result["candidates"].items():
        s = candidate["summary"]
        g = s["independent_failure_groups"]
        vals = [g[k] for k in ("both_fail", "missing_anchors_only", "edit_limit_only", "passes_both", "missing_rewrite")]
        vals += [s["length_alone_exceeds_limit"], s["at_generation_cap"]]
        lines.append(f"| {label} | " + " | ".join(map(str, vals)) + " |")
    lines += ["", "## Length audit", "",
              "Both lengths use the guard's case-folded whitespace tokens after evidence_text removes structural image labels and retains captions.",
              "For original length N and output length M, the normalized token edit distance is at least abs(N-M)/max(N,M).",
              "If this lower bound exceeds the configured limit, any wording at those observed lengths must fail that check.",
              "This is an observed-length bound, not a theoretical constraint derived from the model-token generation cap.", "",
              "| Candidate | Original words min/median/max | Rewrite words min/median/max | Edit ratio min/median/max |",
              "|---|---|---|---|"]
    for label, candidate in result["candidates"].items():
        s = candidate["summary"]
        values = []
        for field in ("original_whitespace_tokens", "rewrite_whitespace_tokens", "edit_ratio"):
            stats = s[field]
            values.append(" / ".join(f"{stats[key]:.4g}" for key in ("min", "median", "max")) if stats else "n/a")
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines += ["", "## Anchor types", "",
              "Counts are queries with at least one missing anchor of that type. Types overlap and must not be added together.",
              "Required counts include all queries; missing counts cover the nonempty rewrites for which checks ran.", "",
              "| Candidate | Type | Required in queries | Missing in queries |",
              "|---|---|---:|---:|"]
    for label, candidate in result["candidates"].items():
        for kind, stats in candidate["summary"]["anchor_types"].items():
            lines.append(f"| {label} | {kind} | {stats['queries_with_required_type']} | {stats['queries_missing_type']} |")
    lines += ["", "Frequent missing strings (case-folded and counted once per query and type):", ""]
    for label, candidate in result["candidates"].items():
        lines.append(f"### {label}")
        lines += ["", "| Type | String | Required in queries | Missing in queries |", "|---|---|---:|---:|"]
        for kind, stats in candidate["summary"]["anchor_types"].items():
            for row in stats["most_often_missing"][:5]:
                value = row["value"].replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {kind} | {value} | {row['required_in_queries']} | {row['missing_in_queries']} |")
        lines.append("")
    lines += ["## Check-removal counterfactuals on fixed text", "",
              "These are acceptance counts only: no rewrites were edited, no thresholds were changed in retrieval, and no retrieval scores were recomputed.", "",
              "| Candidate | Both checks | Anchor check only | Edit check only | Neither (nonempty) |", "|---|---:|---:|---:|---:|"]
    for label, candidate in result["candidates"].items():
        c = candidate["summary"]["posthoc_acceptance_counts_no_retrieval_scoring"]
        vals = [c[k] for k in ("both_checks", "anchor_check_only", "edit_check_only", "neither_check_nonempty_outputs")]
        lines.append(f"| {label} | " + " | ".join(map(str, vals)) + " |")
    lines += ["", "## Diagnostic examples", "",
              "Examples follow declared failure-pattern rules and natural query-id order, without consulting retrieval outcomes.",
              "Full original captioned text, output text and missing strings are in examples.json.", ""]
    for example in examples:
        row = example["diagnostics"]
        lines += [f"### {example['candidate']}, query {example['query_id']}", "",
                  f"Selection rule: {example['selection_rule']}.",
                  f"Original/rewrite whitespace lengths: {row['original_whitespace_tokens']}/{row['rewrite_whitespace_tokens']}; "
                  f"length floor: {row['length_edit_lower_bound']:.4f}; actual edit ratio: {row['edit_ratio']:.4f}.",
                  f"Missing checks: {len(row['missing_anchors'])}; finish reason: {row['finish_reason']}.", "",
                  "Rewrite: " + (example["rewrite"] or "(missing)").replace("\n", " "), ""]
    lines += ["## Interpretation limits", "",
              "- Whitespace-token edit lengths and model-token generation counts are different units.",
              "- A length-cap finish can be a truncation; a stop finish below the cap does not show that increasing the cap would lengthen the output.",
              "- A selected or missing string's frequency does not establish whether it is useful evidence. Review question and caption context before changing selection.",
              "- The guard's substring checks may match inside another word; passing them is not proof of semantic faithfulness.",
              "- The direct conditions are audited with the same checks post hoc; this is not a new guarded-retrieval evaluation of those conditions.",
              "- Acceptance counterfactuals do not establish retrieval gains. Any changed policy needs a separately labeled controlled evaluation.", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="hash-bound snapshot from export_anchor_analysis.py")
    p.add_argument("--verify-evaluation", action="append", nargs=2, default=[], metavar=("LABEL", "METRICS_OR_REPORT"))
    p.add_argument("--examples-for", nargs="+", default=None, metavar="LABEL")
    p.add_argument("--examples", type=int, default=5)
    p.add_argument("--out-dir", required=True, type=Path, help="new output folder; existing folders are refused")
    p.add_argument("--details", type=Path, help="optional per-query diagnostic JSONL, without full query or rewrite text")
    args = p.parse_args()
    try:
        raw = args.input.read_bytes()
        snapshot = json.loads(raw)
        result = analyze_snapshot(snapshot)
        labels = [label for label, _ in args.verify_evaluation]
        if len(labels) != len(set(labels)):
            raise ValueError("duplicate evaluation labels")
        verified = []
        for label, path in args.verify_evaluation:
            content = Path(path).read_bytes()
            saved = json.loads(content)
            if "metrics" in saved and saved.get("anchor_guard_settings") != result["settings"]:
                raise ValueError(f"{label}: saved report/snapshot settings mismatch")
            metrics = saved["metrics"]["guarded"] if "metrics" in saved else saved
            verify_evaluation(result, label, metrics)
            verified.append({"candidate": label, "sha256": hashlib.sha256(content).hexdigest(),
                             "per_query_decisions_matched": result["n_queries"]})
        examples = select_examples(snapshot, result, args.examples_for or sorted(result["candidates"]), args.examples)
        result["provenance"] = {"input_sha256": hashlib.sha256(raw).hexdigest(),
                                "input_source_commit": snapshot.get("source_commit"),
                                "original_text_hashes_verified": result["n_queries"],
                                "verified_evaluations": verified}
        if args.out_dir.exists() or (args.details is not None and args.details.exists()):
            raise FileExistsError("output already exists; use a fresh output folder/details path")
        report = markdown(result, examples)
        args.out_dir.mkdir(parents=True)
        if args.details is not None:
            args.details.parent.mkdir(parents=True, exist_ok=True)
            with args.details.open("x", encoding="utf-8") as f:
                for label, candidate in result["candidates"].items():
                    for qid, row in candidate["per_query"].items():
                        f.write(json.dumps({"candidate": label, "query_id": qid, **row}, ensure_ascii=False, allow_nan=False) + "\n")
        summary = {**result, "candidates": {label: {key: value for key, value in item.items() if key != "per_query"}
                                           for label, item in result["candidates"].items()}}
        for name, data in (("summary.json", summary), ("examples.json", examples)):
            with (args.out_dir / name).open("x", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.write("\n")
        (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.error(str(error))
    print(f"Analyzed {result['n_queries']} queries; verified {len(verified)} saved evaluations.")
    for label, candidate in result["candidates"].items():
        s = candidate["summary"]
        print(f"{label}: {s['independent_failure_groups']}; length floor fails {s['length_alone_exceeds_limit']}/{s['n_queries']}")
    print(f"Saved {args.out_dir} (no retrieval scoring performed).")


if __name__ == "__main__":
    main()
