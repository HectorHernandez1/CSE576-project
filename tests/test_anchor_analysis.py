"""Scientific/data-integrity checks for post-hoc anchor rejection analysis (CPU only)."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mmrqr.rewrite.anchor_analysis import analyze_snapshot, length_edit_floor, select_examples, verify_evaluation
from mmrqr.rewrite.anchor_guard import query_sha256

ROOT = Path(__file__).resolve().parents[1]


def case(qid, rewrite, original="FEMA flood zone insurance", anchors=None, tokens=None, finish="stop"):
    return {"query_id": str(qid), "original": original, "source_sha256": query_sha256(original),
            "anchors": anchors or {"rare_terms": [], "entities": ["FEMA"], "numerics": []},
            "rewrites": {"candidate": {"query_id": str(qid), "text": rewrite, "model": "fixture",
                                       "n_tokens": tokens, "finish_reason": finish}}}


def snapshot(*cases):
    return {"schema_version": 1, "subset": "fixture", "settings": {"max_edit_ratio": .5, "max_new_tokens": 100},
            "cases": list(cases)}


def summary(result):
    return result["candidates"]["candidate"]["summary"]


class AnchorAnalysisTests(unittest.TestCase):
    def test_length_floor_boundary_and_image_label_units(self):
        self.assertEqual(length_edit_floor("a b c d", "a b"), .5)
        self.assertEqual(length_edit_floor("a", "a b c d"), .75)
        self.assertEqual(length_edit_floor("", ""), 0)
        self.assertEqual(length_edit_floor("a [Image 92: b c d]", "a b"), .5)
        data = snapshot(case("0", "a b", "a b c d", {"rare_terms": [], "entities": [], "numerics": []}))
        row = analyze_snapshot(data)["candidates"]["candidate"]["per_query"]["0"]
        self.assertFalse(row["length_alone_exceeds_limit"])
        self.assertEqual(row["reason"], "kept_rewrite")

    def test_precedence_does_not_hide_independent_failure_overlap(self):
        data = snapshot(case("0", "General storm protection coverage"),
                        case("1", "Federal flood zone insurance"),
                        case("2", "FEMA storm protection coverage"),
                        case("3", "FEMA flood risk coverage"))
        s = summary(analyze_snapshot(data))
        self.assertEqual(s["primary_reasons"]["missing_anchor"], 2)
        self.assertEqual(s["independent_failure_groups"], {
            "both_fail": 1, "missing_anchors_only": 1, "edit_limit_only": 1,
            "passes_both": 1, "missing_rewrite": 0})
        self.assertEqual(s["posthoc_acceptance_counts_no_retrieval_scoring"], {
            "both_checks": 1, "anchor_check_only": 2, "edit_check_only": 2,
            "neither_check_nonempty_outputs": 4})
        self.assertEqual(s["length_alone_exceeds_limit"], 0)

    def test_missing_rewrite_is_not_counted_as_passing_skipped_checks(self):
        s = summary(analyze_snapshot(snapshot(case("0", None))))
        self.assertEqual(s["independent_failure_groups"]["missing_rewrite"], 1)
        self.assertEqual(s["posthoc_acceptance_counts_no_retrieval_scoring"]["anchor_check_only"], 0)
        self.assertIsNone(s["anchor_types"]["entity"]["missing_query_rate_given_nonempty_required_type"])
        self.assertEqual(s["length_edit_lower_bound"], {})

    def test_rates_deduplicate_case_variants_and_keep_types_separate(self):
        a = {"rare_terms": ["FEMA", "fema"], "entities": ["FEMA"], "numerics": []}
        s = summary(analyze_snapshot(snapshot(case("0", "General storm protection coverage", anchors=a))))
        rare, entity = s["anchor_types"]["rare_term"], s["anchor_types"]["entity"]
        self.assertEqual(rare["missing_string_query_pairs_casefolded"], 1)
        self.assertEqual(entity["missing_string_query_pairs_casefolded"], 1)
        self.assertEqual(rare["most_often_missing"][0]["missing_in_queries"], 1)
        self.assertIsNone(s["anchor_types"]["numeric"]["missing_query_rate_given_nonempty_required_type"])

    def test_stale_original_is_rejected(self):
        data = snapshot(case("0", "FEMA flood risk coverage"))
        data["cases"][0]["original"] += " changed"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            analyze_snapshot(data)

    def test_duplicate_source_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate query"):
            analyze_snapshot(snapshot(case("0", "FEMA"), case("0", "FEMA")))

    def test_candidate_identity_and_coverage_are_validated(self):
        for mutation, message in (
            (lambda data: data["cases"][0]["rewrites"]["candidate"].update(query_id="other"), "id mismatch"),
            (lambda data: data["cases"][1]["rewrites"].clear(), "same queries"),
            (lambda data: data["cases"][1]["rewrites"]["candidate"].update(model="another"), "mixed model"),
        ):
            with self.subTest(message=message):
                data = snapshot(case("0", "FEMA"), case("1", "FEMA"))
                mutation(data)
                with self.assertRaisesRegex(ValueError, message):
                    analyze_snapshot(data)

    def test_invalid_thresholds_and_generation_units_are_rejected(self):
        for value in (float("nan"), float("inf"), -.1, 1.1, True):
            data = snapshot(case("0", "FEMA"))
            data["settings"]["max_edit_ratio"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                analyze_snapshot(data)
        data = snapshot(case("0", "FEMA", tokens=101))
        with self.assertRaisesRegex(ValueError, "count conflicts"):
            analyze_snapshot(data)

    def test_model_tokens_are_not_substituted_for_whitespace_lengths(self):
        data = snapshot(case("0", "FEMA", original="FEMA " + "flood " * 19, tokens=99))
        row = analyze_snapshot(data)["candidates"]["candidate"]["per_query"]["0"]
        self.assertEqual(row["rewrite_whitespace_tokens"], 1)
        self.assertEqual(row["generation_model_tokens"], 99)
        self.assertEqual(row["length_edit_lower_bound"], .95)
        self.assertFalse(row["at_generation_cap"])
        self.assertEqual(row["finish_reason"], "stop")

    def test_saved_evaluation_reproduction_detects_tampering(self):
        result = analyze_snapshot(snapshot(case("0", "General storm protection coverage")))
        metrics = {"subset": "fixture", "per_query": {"0": {}}, "guardrail": {
            "max_edit_ratio": .5, "n_queries": 1, "rewrites_used": 0,
            "anchor_fallbacks": 1, "edit_limit_fallbacks": 0, "missing_rewrite_fallbacks": 0,
            "rejected_rewrites": {"0": {"reason": "missing_anchor", "edit_ratio": 1.0,
                "missing_anchors": [{"kind": "entity", "value": "FEMA"}]}}}}
        verify_evaluation(result, "candidate", metrics)
        for field, value in (("reason", "edit_limit"), ("edit_ratio", .75), ("missing_anchors", [])):
            bad = copy.deepcopy(metrics)
            bad["guardrail"]["rejected_rewrites"]["0"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_evaluation(result, "candidate", bad)
        bad = copy.deepcopy(metrics)
        bad["per_query"] = {"foreign": {}}
        with self.assertRaisesRegex(ValueError, "query set"):
            verify_evaluation(result, "candidate", bad)

    def test_saved_evaluation_omits_missing_rewrite_from_rejected_details(self):
        result = analyze_snapshot(snapshot(case("0", None)))
        metrics = {"subset": "fixture", "per_query": {"0": {}}, "guardrail": {
            "max_edit_ratio": .5, "n_queries": 1, "rewrites_used": 0,
            "anchor_fallbacks": 0, "edit_limit_fallbacks": 0, "missing_rewrite_fallbacks": 1,
            "rejected_rewrites": {}}}
        verify_evaluation(result, "candidate", metrics)

    def test_examples_are_deterministic_unique_and_not_chosen_by_scores(self):
        data = snapshot(case("10", "FEMA storm protection coverage"), case("2", "FEMA storm protection coverage"),
                        case("3", "Federal flood zone insurance"), case("4", "General storm protection coverage"),
                        case("9", "General storm protection coverage", tokens=100, finish="length"))
        result = analyze_snapshot(data)
        examples = select_examples(data, result, ["candidate"], 5)
        self.assertEqual([row["query_id"] for row in examples], ["2", "3", "4", "9"])
        self.assertEqual(len({(row["candidate"], row["query_id"]) for row in examples}), len(examples))
        data["cases"].reverse()
        self.assertEqual(examples, select_examples(data, analyze_snapshot(data), ["candidate"], 5))

    def test_cli_refuses_generation_setting_drift_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, report, out = root / "input.json", root / "saved.json", root / "out"
            data = snapshot(case("0", "FEMA"))
            source.write_text(json.dumps(data))
            report.write_text(json.dumps({"anchor_guard_settings": {**data["settings"], "max_new_tokens": 200},
                                          "metrics": {"guarded": {}}}))
            command = [sys.executable, str(ROOT / "scripts/eval/analyze_anchor_rejections.py"),
                       "--input", str(source), "--verify-evaluation", "candidate", str(report), "--out-dir", str(out)]
            run = subprocess.run(command, cwd=root, env={**os.environ, "PYTHONPATH": str(ROOT)},
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("settings mismatch", run.stderr)
            self.assertFalse(out.exists())

    def test_cli_outputs_are_portable_and_cannot_overwrite_prior_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, out, details = root / "input.json", root / "output", root / "details.jsonl"
            source.write_text(json.dumps(snapshot(case("0", "General storm protection coverage"))))
            env = {**os.environ, "PYTHONPATH": str(ROOT)}
            command = [sys.executable, str(ROOT / "scripts/eval/analyze_anchor_rejections.py"),
                       "--input", str(source), "--out-dir", str(out), "--details", str(details)]
            first = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertTrue((out / "report.md").is_file())
            self.assertEqual(len(details.read_text().splitlines()), 1)
            before = (out / "summary.json").read_bytes()
            second = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(before, (out / "summary.json").read_bytes())
            data = json.loads(source.read_text())
            data["cases"][0]["original"] += " stale"
            source.write_text(json.dumps(data))
            command[command.index(str(out))] = str(root / "invalid")
            failed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
