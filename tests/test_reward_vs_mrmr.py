"""reward_vs_mrmr.py: the rewrite parts the offline reward check can pay for (docs/evqa_tuning.md step 6)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("reward_vs_mrmr", REPO / "scripts" / "eval" / "reward_vs_mrmr.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_draft_part_is_the_text_after_the_last_third_step():
    m = _load()
    bright = "(1) The problem is the plant's height.\n(2) The documents should give the species and its size.\n(3) Draft an answer: The plant is Heracleum, up to 5 m."
    assert m.draft_part(bright) == "The plant is Heracleum, up to 5 m."
    assert m.draft_part("(1) a (2) b (3) Drafted answer. Yes, it is poisonous.") == "Yes, it is poisonous."
    assert m.draft_part("(1) a\n(2) b\n(3) The plant is poisonous.") == "The plant is poisonous."
    assert m.draft_part("**(1)** a\n**(2)** b\n**(3) Draft an answer**\nCalifornia.") == "California."
    assert m.draft_part("(3) see step (3) above. (3) Draft an answer: final") == "final"     # the last marker wins
    assert m.draft_part("(1) a (2) b") is None and m.draft_part("(3) Draft an answer:") is None and m.draft_part("") is None


def test_rewrite_part_dispatch():
    m = _load()
    assert m.REWRITE_PARTS == ("whole", "answer", "draft")
    text = "<think>(3) Draft an answer: not this</think><answer>this</answer>"
    assert m.rewrite_part(text, "whole") == text
    assert m.rewrite_part(text, "answer") == "this"
    assert m.rewrite_part("(3) Draft an answer: that", "draft") == "that"
