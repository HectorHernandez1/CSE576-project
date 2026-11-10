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


def test_eval_policy_scores_a_prompt_variant_run_with_the_prompt_it_trained_on():
    """A run trained with prompt.variant (runs 26 and 27, docs/evqa_tuning.md step 4) is rewritten with the same
    template, read back from its resolved config; the trainer, the report and the rewriter all take the template from
    mmrqr.common.config.rewrite_template, never from index.yaml directly."""
    text = (REPO / "scripts" / "grpo" / "03_eval_policy.sh").read_text()
    assert "config.resolved.json" in text and '["grpo"]' in text and '"variant"' in text
    assert re.search(r"01_prompted_vlm\.py .*prompt_args", text), "the rewriter gets --prompt-variant when the run has one"
    rewriter = (REPO / "scripts" / "rewrite" / "01_prompted_vlm.py").read_text()
    assert '"--prompt-variant"' in rewriter and '"--out-name"' in rewriter
    assert "rewrite_template(cfg, args.prompt_variant)" in rewriter
    for f in ("mmrqr/train/grpo/run.py", "scripts/grpo/04_report_run.py"):
        src = (REPO / f).read_text()
        assert 'rewrite_template(index_cfg, cfg["prompt"].get("variant"))' in src, f
        assert 'index_cfg["rewrite"]["prompt_template"]' not in src, f


def test_sol_eval_wrapper_still_delegates_to_the_desktop_script():
    text = (REPO / "scripts" / "grpo" / "sol_eval.sbatch").read_text()
    assert 'scripts/grpo/03_eval_policy.sh "$@"' in text


def test_eval_policy_scores_the_answer_part_when_the_reward_embedded_it():
    """A run trained with reward.completion_part=answer (the think_answer prompt, docs/evqa_tuning.md step 6) is scored on
    the <answer> text of its rewrites: the part is read from the resolved config and passed to eval_stage2.py."""
    text = (REPO / "scripts" / "grpo" / "03_eval_policy.sh").read_text()
    assert '"completion_part"' in text and 'or "whole"' in text
    assert re.search(r'eval_stage2\.py .*"\$\{part_args\[@\]\}"', text), "every eval_stage2 call gets --rewrite-part"
    stage2 = (REPO / "scripts" / "eval" / "eval_stage2.py").read_text()
    assert "--rewrite-part" in stage2 and "load_rewrites(rewrites_dir / f\"{subset}.jsonl\", args.rewrite_part)" in stage2
    assert '"rewrite_part"' in stage2, "metrics.json records which part was scored"
