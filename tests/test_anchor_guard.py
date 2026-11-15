"""CPU checks for the paper-aligned direct rewrite wrapper."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from mmrqr.rewrite.anchor_guard import (
    AnchorSet, anchors_for_query, document_frequencies, guard_rewrite, load_anchor_records,
    query_sha256, select_anchors, token_edit_ratio,
)
from mmrqr.rewrite.rewrites import apply_rewrite


def analyze(texts):
    return [[{"insurers": "insur"}.get(term, term) for term in text.lower().split() if term != "the"]
            for text in texts]


class AnchorGuardTests(unittest.TestCase):
    def test_df_counts_documents_instead_of_repetitions(self):
        count, df = document_frequencies(["brake brake rotor", "brake pad"], analyze)
        self.assertEqual(count, 2)
        self.assertEqual(df, {"brake": 2, "rotor": 1, "pad": 1})

    def test_rare_terms_follow_idf_and_keep_the_original_surface(self):
        a = select_anchors("The Insurers discuss zircon", 100, {"insur": 3, "discuss": 4}, analyze, [])
        self.assertEqual(a.rare_terms, ("Insurers", "zircon"))

    def test_ner_and_digit_anchors_keep_caption_content_but_ignore_the_label(self):
        a = select_anchors('Check [Image 2: FEMA recommends 120 mm and 0.5 MPa]', 1, {}, analyze, ["FEMA"])
        self.assertEqual(a.entities, ("FEMA",))
        self.assertEqual(a.numerics, ("120", "0", "5"))

    def test_maximal_digit_runs_distinguish_120_and_1120(self):
        q = "AX-17 bracket specification 120 mm"
        r = "AX-17 bracket specification 1120 mm"
        d = guard_rewrite(q, r, AnchorSet(numerics=("17", "120")))
        self.assertEqual(d.text, q)
        self.assertEqual(d.missing_anchors, (("numeric", "120"),))

    def test_entity_preservation_uses_case_insensitive_span_matching(self):
        q = "FEMA flood zone insurance"
        d = guard_rewrite(q, "fema flood risk insurance", AnchorSet(entities=("FEMA",)))
        self.assertEqual(d.reason, "kept_rewrite")
        d = guard_rewrite(q, "Federal flood zone insurance", AnchorSet(entities=("FEMA",)))
        self.assertEqual(d.reason, "missing_anchor")
        self.assertEqual(d.text, q)

    def test_edit_ratio_boundary_and_fallback_with_all_anchors_present(self):
        q = "FEMA flood zone insurance"
        a = AnchorSet(entities=("FEMA",))
        boundary = guard_rewrite(q, "FEMA flood risk coverage", a)
        self.assertEqual(boundary.edit_ratio, 0.5)
        self.assertEqual(boundary.reason, "kept_rewrite")
        d = guard_rewrite(q, "FEMA storm protection coverage", a)
        self.assertEqual(d.edit_ratio, 0.75)
        self.assertEqual(d.reason, "edit_limit")
        self.assertEqual(d.text, q)
        self.assertEqual(token_edit_ratio("FEMA flood insurance", "FEMA flood zone insurance"), 0.25)

    def test_missing_rewrite_and_other_modes(self):
        q, r = "FEMA flood zone insurance", "General flood insurance"
        a = AnchorSet(entities=("FEMA",))
        self.assertEqual(guard_rewrite(q, None, a).reason, "missing_rewrite")
        self.assertEqual(apply_rewrite(q, r, "guarded", anchors=a), q)
        self.assertEqual(apply_rewrite(q, r, "replace"), r)
        self.assertEqual(apply_rewrite(q, r, "append"), q + "\n" + r)

    def test_saved_anchors_are_bound_to_the_same_captioned_query(self):
        q = "AX-17 120 mm"
        a = AnchorSet(numerics=("17", "120"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "design.jsonl"
            path.write_text(json.dumps({"query_id": "q", "source_sha256": query_sha256(q), "anchors": asdict(a)}))
            records = load_anchor_records(path)
        self.assertEqual(anchors_for_query(records, "q", q), a)
        with self.assertRaisesRegex(ValueError, "changed"):
            anchors_for_query(records, "q", "AX-17 100 mm")
        with self.assertRaisesRegex(ValueError, "no evidence anchors"):
            anchors_for_query(records, "other", q)
