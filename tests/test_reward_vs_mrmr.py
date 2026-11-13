"""reward_vs_mrmr.py: the rewrite parts the offline reward check can pay for (docs/evqa_tuning.md step 6)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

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


def test_floor_sweep_parsing_and_table():
    import math
    m = _load()
    assert m.parse_sweep(["60:0.03", "40:0.01"]) == [(60, 0.03), (40, 0.01)] and m.parse_sweep(None) == []
    assert m.floor_key(60, 0.03) == "60:0.03" and m.floor_key(100, 0.1) == "100:0.1"
    import pytest
    with pytest.raises(SystemExit):
        m.parse_sweep(["sixty:0.03"])
    # three short rewrites that lost on MRMR (the reward blind to it) and three long ones that gained a little
    gain = [0.01, 0.01, 0.01, 0.011, 0.012, 0.013]
    dn = [-0.2, -0.15, -0.1, 0.05, 0.1, 0.2]
    tokens = [10, 20, 40, 80, 120, 200]
    t = m.floor_table(gain, dn, tokens, [(60, 0.03), (0, 0.03)])
    f = t["60:0.03"]
    assert f["frac_under_floor"] == pytest.approx(0.5) and f["mean_penalty"] == pytest.approx((0.025 + 0.02 + 0.01) / 6)
    assert f["spearman_per_query"] == pytest.approx(1.0)      # the floor orders the short ones as MRMR does
    assert f["reward_gain"] == pytest.approx(np.mean(gain) - f["mean_penalty"])
    assert f["sign_agreement"] == pytest.approx(1.0)           # the 40-token rewrite nets exactly 0, which counts as not positive
    off = t["0:0.03"]                                          # F=0: no floor, the plain reward
    assert off["mean_penalty"] == 0 and off["frac_under_floor"] == 0 and off["reward_gain"] == pytest.approx(np.mean(gain))
    assert math.isnan(m.floor_table([], [], [], [(60, 0.03)])["60:0.03"]["spearman_per_query"])
