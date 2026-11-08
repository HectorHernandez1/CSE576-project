"""The <think> -> <answer> format (review/ablations.md 5.3): only the answer part is the query."""

from __future__ import annotations

import pytest

from mmrqr.common.answer_tags import PARTS, answer_part, completion_part


def test_answer_part_takes_the_first_closed_pair():
    assert answer_part("<think>the image shows a snake</think><answer>Crotalus pyrrhus diet</answer>") == "Crotalus pyrrhus diet"
    assert answer_part("<think>x</think>\n<answer>\n  multi\nline \n</answer> trailing") == "multi\nline"
    assert answer_part("<ANSWER>upper</ANSWER>") == "upper"
    assert answer_part("<answer>first</answer><answer>second</answer>") == "first"
    assert answer_part("<think>x</think><answer>unclosed") is None          # a <think> that ate the budget
    assert answer_part("no tags at all") is None and answer_part("") is None and answer_part(None) is None
    assert answer_part("<answer>  </answer>") == ""                         # closed but empty: an empty query


def test_completion_part_modes():
    assert PARTS == ("whole", "answer")
    assert completion_part("<answer>q</answer>", "whole") == "<answer>q</answer>"
    assert completion_part("<answer>q</answer>", "answer") == "q"
    assert completion_part("q", "answer") is None
    with pytest.raises(ValueError, match="part must be"):
        completion_part("q", "draft")
