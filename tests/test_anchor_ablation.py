"""Controlled check removal must preserve fallback and the default guard contract."""

import unittest

from mmrqr.rewrite.anchor_guard import AnchorSet, guard_rewrite


class AnchorAblationTests(unittest.TestCase):
    original = "FEMA flood zone insurance"
    anchors = AnchorSet(entities=("FEMA",))

    def test_both_fail_and_only_the_enabled_checks_control_fallback(self):
        rewrite = "General storm protection coverage"
        expected = {"both": "missing_anchor", "anchors": "missing_anchor",
                    "edit": "edit_limit", "none": "kept_rewrite"}
        for checks, reason in expected.items():
            with self.subTest(checks=checks):
                decision = guard_rewrite(self.original, rewrite, self.anchors, checks=checks)
                self.assertEqual(decision.reason, reason)
                self.assertEqual(decision.text, rewrite if checks == "none" else self.original)
                self.assertEqual(decision.edit_ratio, 1.0)

    def test_anchor_preserving_large_edit_is_kept_only_without_edit_check(self):
        rewrite = "FEMA storm protection coverage"
        for checks in ("both", "anchors", "edit", "none"):
            with self.subTest(checks=checks):
                decision = guard_rewrite(self.original, rewrite, self.anchors, checks=checks)
                self.assertEqual(decision.reason, "edit_limit" if checks in {"both", "edit"} else "kept_rewrite")
                self.assertEqual(decision.edit_ratio, .75)

    def test_small_edit_losing_entity_is_kept_only_without_anchor_check(self):
        rewrite = "Federal flood zone insurance"
        for checks in ("both", "anchors", "edit", "none"):
            with self.subTest(checks=checks):
                decision = guard_rewrite(self.original, rewrite, self.anchors, checks=checks)
                self.assertEqual(decision.reason, "missing_anchor" if checks in {"both", "anchors"} else "kept_rewrite")
                self.assertEqual(decision.edit_ratio, .25)

    def test_exact_edit_boundary_passes_all_conditions(self):
        rewrite = "FEMA flood risk coverage"
        for checks in ("both", "anchors", "edit", "none"):
            with self.subTest(checks=checks):
                decision = guard_rewrite(self.original, rewrite, self.anchors, checks=checks)
                self.assertEqual(decision.reason, "kept_rewrite")
                self.assertEqual(decision.text, rewrite)
                self.assertEqual(decision.edit_ratio, .5)

    def test_missing_outputs_fall_back_even_when_no_checks_are_enabled(self):
        for rewrite in (None, "", " \n\t"):
            for checks in ("both", "anchors", "edit", "none"):
                with self.subTest(rewrite=rewrite, checks=checks):
                    decision = guard_rewrite(self.original, rewrite, self.anchors, checks=checks)
                    self.assertEqual(decision.reason, "missing_rewrite")
                    self.assertEqual(decision.text, self.original)
                    self.assertIsNone(decision.edit_ratio)

    def test_unknown_check_selection_is_rejected_even_for_empty_output(self):
        for rewrite in (None, "FEMA"):
            with self.subTest(rewrite=rewrite), self.assertRaisesRegex(ValueError, "unknown guard checks"):
                guard_rewrite(self.original, rewrite, self.anchors, checks="typo")

    def test_anchor_only_preserves_numeric_run_matching(self):
        anchors = AnchorSet(numerics=("120",))
        bad = guard_rewrite("length 120 mm", "length 1120 mm", anchors, checks="anchors")
        self.assertEqual(bad.reason, "missing_anchor")
        self.assertEqual(bad.missing_anchors, (("numeric", "120"),))
        good = guard_rewrite("length 120 mm", "find vehicle requirements for 120 mm length", anchors, checks="anchors")
        self.assertEqual(good.reason, "kept_rewrite")


if __name__ == "__main__":
    unittest.main()
