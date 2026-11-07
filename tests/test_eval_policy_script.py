"""scripts/grpo/03_eval_policy.sh scores a trained policy in both modes under the 8B (docs/evqa_tuning.md, step 1)."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_eval_policy_scores_replace_and_append_with_the_8b_and_replace_with_the_4b():
    text = (REPO / "scripts" / "grpo" / "03_eval_policy.sh").read_text()
    assert 'modes="replace"' in text, "the default (4B) pass is replace mode"
    assert re.search(r'\*8B.*modes="replace append"', text), "the 8B pass scores both modes"
    assert "--rewrite-mode $modes" in text
    assert "eval-append/" in text, "the header documents where the append metrics land"


def test_sol_eval_wrapper_still_delegates_to_the_desktop_script():
    text = (REPO / "scripts" / "grpo" / "sol_eval.sbatch").read_text()
    assert 'scripts/grpo/03_eval_policy.sh "$@"' in text
