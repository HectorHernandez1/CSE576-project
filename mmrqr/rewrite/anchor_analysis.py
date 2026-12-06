"""Post-hoc diagnostics for fixed rewrites; no changes to retrieval or guard policy."""

from __future__ import annotations

import math
import statistics
from collections import Counter

from mmrqr.rewrite.anchor_guard import AnchorSet, evidence_text, guard_rewrite, query_sha256

KINDS = {"rare_term": "rare_terms", "entity": "entities", "numeric": "numerics"}
GROUPS = ("both_fail", "missing_anchors_only", "edit_limit_only", "passes_both", "missing_rewrite")
REASONS = ("missing_anchor", "edit_limit", "kept_rewrite", "missing_rewrite")


def length_edit_floor(original: str, rewrite: str) -> float:
    """Necessary edit-ratio lower bound at these observed whitespace-token lengths."""
    n, m = (len(evidence_text(text).casefold().split()) for text in (original, rewrite))
    return abs(n - m) / max(n, m) if max(n, m) else 0.0


def _stats(values: list[float | int]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)} if values else {}


def _qid_order(qid: str) -> tuple:
    return (0, int(qid), qid) if qid.isdecimal() else (1, qid)


def analyze_snapshot(snapshot: dict) -> dict:
    """Recompute both independent failures using the production guard and bound input hashes.

    Anchor-string counts are case-folded, deduplicated within each query and type.
    They are lexical checks, not a measure of semantic preservation or retrieval quality.
    """
    if type(snapshot.get("schema_version")) is not int or snapshot["schema_version"] != 1:
        raise ValueError("unsupported analysis snapshot schema")
    settings = snapshot["settings"]
    limit, cap = settings["max_edit_ratio"], settings["max_new_tokens"]
    if type(limit) not in (int, float) or not math.isfinite(limit) or not 0 <= limit <= 1:
        raise ValueError("max_edit_ratio must be finite and between zero and one")
    if type(cap) is not int or cap <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    cases = snapshot["cases"]
    if not cases:
        raise ValueError("snapshot must contain queries")
    labels = sorted(cases[0]["rewrites"])
    if not labels:
        raise ValueError("snapshot must contain candidate rewrites")
    seen = set()
    validated = []
    for case in cases:
        qid, original = str(case["query_id"]), case["original"]
        if not qid or qid in seen:
            raise ValueError(f"empty or duplicate query id: {qid}")
        seen.add(qid)
        if not isinstance(original, str) or query_sha256(original) != case["source_sha256"]:
            raise ValueError(f"query {qid}: original text/hash mismatch")
        if sorted(case["rewrites"]) != labels:
            raise ValueError(f"query {qid}: candidates must cover the same queries")
        values = case["anchors"]
        for field in KINDS.values():
            if not isinstance(values.get(field), list) or not all(
                isinstance(value, str) and value.strip() for value in values[field]
            ):
                raise ValueError(f"query {qid}: invalid {field}")
        anchors = AnchorSet(**{field: tuple(values[field]) for field in KINDS.values()})
        validated.append((qid, original, anchors, case["rewrites"]))
    validated.sort(key=lambda row: _qid_order(row[0]))
    candidates = {}
    for label in labels:
        rows, models = {}, set()
        required = {kind: Counter() for kind in KINDS}
        missing = {kind: Counter() for kind in KINDS}
        required_queries, evaluated_queries, missing_queries = Counter(), Counter(), Counter()
        for qid, original, anchors, rewrites in validated:
            item = rewrites[label]
            if not isinstance(item, dict) or str(item.get("query_id")) != qid:
                raise ValueError(f"{label}/{qid}: rewrite/query id mismatch")
            text, tokens = item.get("text"), item.get("n_tokens")
            if text is not None and not isinstance(text, str):
                raise ValueError(f"{label}/{qid}: rewrite text must be text or null")
            if tokens is not None and (type(tokens) is not int or not 0 <= tokens <= cap):
                raise ValueError(f"{label}/{qid}: generation-token count conflicts with cap")
            if item.get("model") is not None:
                models.add(item["model"])
            decision = guard_rewrite(original, text, anchors, limit)
            nonempty = decision.reason != "missing_rewrite"
            lost = bool(decision.missing_anchors)
            edit_fails = decision.edit_ratio is not None and decision.edit_ratio > limit
            group = ("both_fail" if lost and edit_fails else "missing_anchors_only" if lost
                     else "edit_limit_only" if edit_fails else "passes_both") if nonempty else "missing_rewrite"
            floor = length_edit_floor(original, text) if nonempty else None
            if floor is not None and floor > decision.edit_ratio + 1e-12:
                raise ValueError(f"{label}/{qid}: edit distance violates its length lower bound")
            rows[qid] = {
                "reason": decision.reason, "failure_group": group,
                "anchor_count": decision.anchor_count,
                "missing_anchors": [{"kind": kind, "value": value} for kind, value in decision.missing_anchors],
                "edit_ratio": decision.edit_ratio,
                "original_whitespace_tokens": len(evidence_text(original).casefold().split()),
                "rewrite_whitespace_tokens": len(evidence_text(text or "").casefold().split()),
                "length_edit_lower_bound": floor,
                "length_alone_exceeds_limit": floor > limit if floor is not None else None,
                "generation_model_tokens": tokens, "finish_reason": item.get("finish_reason"),
                "at_generation_cap": tokens >= cap if tokens is not None else None,
            }
            for kind, field in KINDS.items():
                selected = {value.casefold() for value in getattr(anchors, field)}
                lost_values = {value.casefold() for k, value in decision.missing_anchors if k == kind}
                required[kind].update(selected)
                missing[kind].update(lost_values)
                required_queries[kind] += bool(selected)
                evaluated_queries[kind] += bool(selected) and nonempty
                missing_queries[kind] += bool(lost_values)
        if len(models) > 1:
            raise ValueError(f"{label}: mixed model identities")
        groups = Counter(row["failure_group"] for row in rows.values())
        primary = Counter(row["reason"] for row in rows.values())
        nonempty = [row for row in rows.values() if row["reason"] != "missing_rewrite"]
        types = {}
        for kind in KINDS:
            top = sorted(missing[kind], key=lambda value: (-missing[kind][value], value))[:10]
            types[kind] = {
                "queries_with_required_type": required_queries[kind],
                "queries_missing_type": missing_queries[kind],
                "nonempty_queries_with_required_type": evaluated_queries[kind],
                "missing_query_rate_given_nonempty_required_type": missing_queries[kind] / evaluated_queries[kind]
                if evaluated_queries[kind] else None,
                "required_string_query_pairs_casefolded": sum(required[kind].values()),
                "missing_string_query_pairs_casefolded": sum(missing[kind].values()),
                "most_often_missing": [
                    {"value": value, "required_in_queries": required[kind][value],
                     "missing_in_queries": missing[kind][value]} for value in top
                ],
            }
        summary = {
            "n_queries": len(rows), "primary_reasons": {key: primary[key] for key in REASONS},
            "independent_failure_groups": {key: groups[key] for key in GROUPS},
            "length_alone_exceeds_limit": sum(row["length_alone_exceeds_limit"] is True for row in nonempty),
            "original_whitespace_tokens": _stats([row["original_whitespace_tokens"] for row in rows.values()]),
            "rewrite_whitespace_tokens": _stats([row["rewrite_whitespace_tokens"] for row in nonempty]),
            "edit_ratio": _stats([row["edit_ratio"] for row in nonempty]),
            "length_edit_lower_bound": _stats([row["length_edit_lower_bound"] for row in nonempty]),
            "finish_reasons": dict(Counter(row["finish_reason"] or "unknown" for row in rows.values())),
            "at_generation_cap": sum(row["at_generation_cap"] is True for row in rows.values()),
            "unknown_generation_token_count": sum(row["generation_model_tokens"] is None for row in rows.values()),
            "anchor_types": types,
            "posthoc_acceptance_counts_no_retrieval_scoring": {
                "both_checks": groups["passes_both"],
                "anchor_check_only": groups["passes_both"] + groups["edit_limit_only"],
                "edit_check_only": groups["passes_both"] + groups["missing_anchors_only"],
                "neither_check_nonempty_outputs": len(nonempty),
            },
        }
        candidates[label] = {"model": next(iter(models), None), "summary": summary, "per_query": rows}
    return {"analysis_schema_version": 1, "subset": snapshot.get("subset"),
            "settings": settings, "n_queries": len(validated), "candidates": candidates}


def verify_evaluation(analysis: dict, label: str, metrics: dict) -> None:
    """Refuse a claimed reproduction if saved per-query guard decisions differ."""
    if label not in analysis["candidates"]:
        raise ValueError(f"unknown candidate: {label}")
    guard = metrics["guardrail"]
    candidate = analysis["candidates"][label]
    rows, summary = candidate["per_query"], candidate["summary"]
    if metrics.get("subset") != analysis["subset"] or set(metrics["per_query"]) != set(rows):
        raise ValueError(f"{label}: saved evaluation query set/subset mismatch")
    if guard["max_edit_ratio"] != analysis["settings"]["max_edit_ratio"]:
        raise ValueError(f"{label}: saved evaluation edit threshold mismatch")
    expected = {
        "n_queries": len(rows), "rewrites_used": summary["primary_reasons"]["kept_rewrite"],
        "anchor_fallbacks": summary["primary_reasons"]["missing_anchor"],
        "edit_limit_fallbacks": summary["primary_reasons"]["edit_limit"],
        "missing_rewrite_fallbacks": summary["primary_reasons"]["missing_rewrite"],
    }
    if any(guard[key] != value for key, value in expected.items()):
        raise ValueError(f"{label}: saved evaluation summary mismatch")
    rejected = {qid for qid, row in rows.items() if row["reason"] in {"missing_anchor", "edit_limit"}}
    if set(guard["rejected_rewrites"]) != rejected:
        raise ValueError(f"{label}: saved evaluation rejected query set mismatch")
    for qid in sorted(rejected):
        saved, actual = guard["rejected_rewrites"][qid], rows[qid]
        for field in ("reason", "missing_anchors"):
            if saved[field] != actual[field]:
                raise ValueError(f"{label}/{qid}: saved {field} mismatch")
        left, right = saved["edit_ratio"], actual["edit_ratio"]
        if (left is None) != (right is None) or (left is not None and not math.isclose(left, right, abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"{label}/{qid}: saved edit ratio mismatch")


def select_examples(snapshot: dict, analysis: dict, labels: list[str], count: int = 5) -> list[dict]:
    """Select cases by diagnostic rules and natural query-id order, never retrieval score."""
    if count < 0 or len(set(labels)) != len(labels):
        raise ValueError("example count must be nonnegative and labels unique")
    if set(labels) - analysis["candidates"].keys():
        raise ValueError("unknown example candidate")
    cases = {str(case["query_id"]): case for case in snapshot["cases"]}
    selected, used = [], set()
    for rule in ("anchors_pass_edit_fails", "missing_anchors_only", "fewest_missing_both_fail", "capped_both_fail"):
        pool = []
        for label in labels:
            rows = analysis["candidates"][label]["per_query"]
            def matches(row: dict) -> bool:
                group = row["failure_group"]
                if rule == "anchors_pass_edit_fails":
                    return group == "edit_limit_only"
                if rule == "missing_anchors_only":
                    return group == "missing_anchors_only"
                if rule == "capped_both_fail":
                    return group == "both_fail" and row["at_generation_cap"] is True
                return group == "both_fail"

            eligible = [(qid, row) for qid, row in rows.items()
                        if (label, qid) not in used and matches(row)]
            eligible.sort(key=lambda pair: (len(pair[1]["missing_anchors"]), _qid_order(pair[0]))
                          if rule == "fewest_missing_both_fail" else (_qid_order(pair[0]),))
            if eligible:
                pool.append((label, *eligible[0]))
        # One minimal-missing both-failure example globally; other rules cover each requested label.
        if rule == "fewest_missing_both_fail":
            pool.sort(key=lambda item: (len(item[2]["missing_anchors"]), labels.index(item[0]), _qid_order(item[1])))
            pool = pool[:1]
        for label, qid, row in pool:
            if len(selected) >= count:
                return selected
            case = cases[qid]
            selected.append({"candidate": label, "query_id": qid, "selection_rule": rule,
                             "diagnostics": row, "original": case["original"],
                             "rewrite": case["rewrites"][label]["text"]})
            used.add((label, qid))
    return selected
