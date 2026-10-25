import json

import pytest

from mmrqr.train.grpo.report import (
    EVAL_COLUMNS,
    TRAIN_COLUMNS,
    completion_examples,
    latest_trainer_state,
    load_completions,
    load_history,
    markdown_table,
    pick_rows,
    question_of,
    render_report,
    summary,
)


def _row(step, reward, **kw):
    r = {"step": step, "reward": reward, "reward_std": 0.05, "reward/base_cos": 0.6, "reward/rewrite_cos": 0.6 + reward,
         "reward/empty_frac": 0.0, "completions/mean_length": 300.0, "completions/clipped_ratio": 0.1, "kl": 0.001 * step,
         "loss": 0.01, "frac_reward_zero_std": 0.0}
    r.update(kw)
    return r


def _run_dir(tmp_path, n_steps=12):
    ck = tmp_path / "checkpoints"
    history = [_row(s, 0.01 * s) for s in range(1, n_steps + 1)]
    history.insert(5, {"step": 5, "eval_reward": 0.02, "eval_reward_std": 0.04, "eval_completions/mean_length": 290.0,
                       "eval_completions/clipped_ratio": 0.0, "eval_reward/empty_frac": 0.0})
    for step, upto in ((5, 6), (n_steps, len(history))):
        d = ck / f"checkpoint-{step}"
        d.mkdir(parents=True)
        (d / "trainer_state.json").write_text(json.dumps({"log_history": history[:upto]}))
    (tmp_path / "config.resolved.json").write_text(json.dumps({"grpo": {}, "smoke": False}))
    return tmp_path


def test_history_comes_from_the_highest_checkpoint(tmp_path):
    run = _run_dir(tmp_path)
    assert latest_trainer_state(run).parent.name == "checkpoint-12"
    train, evals = load_history(run)
    assert [r["step"] for r in train] == list(range(1, 13))
    assert len(evals) == 1 and evals[0]["eval_reward"] == 0.02
    assert load_history(tmp_path / "nope") == ([], [])


def test_pick_rows_and_table():
    rows = [_row(s, 0.0) for s in range(1, 31)]
    picked = [r["step"] for r in pick_rows(rows, 10)]
    assert picked == [1, 2, 3, 4, 5, 11, 21, 30]
    assert pick_rows([], 10) == []
    table = markdown_table(rows[:2], TRAIN_COLUMNS)
    lines = table.splitlines()
    assert lines[0].startswith("| step | reward | reward_std |") and lines[1].startswith("|---:|")
    assert lines[2] == "| 1 | 0.0000 | 0.0500 | 0.600 | 0.600 | 0.00 | 300 | 0.10 | 0.0010 | 0.0100 | 0.00 |"
    assert markdown_table([{"step": 5, "eval_reward": 0.02}], EVAL_COLUMNS).splitlines()[2] == "| 5 | 0.0200 |  |  |  |  |"


def test_summary_and_report(tmp_path):
    run = _run_dir(tmp_path)
    train, evals = load_history(run)
    s = summary(train, evals)
    assert s["reward_first"] == pytest.approx(0.01) and s["reward_last"] == pytest.approx(0.12) and s["steps"] == 12
    assert s["dev_reward_best"] == 0.02 and s["dev_best_step"] == 5
    assert summary([], []) == {}
    cfg = {"policy": {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "lora": {"r": 16}}, "reward": {"embedder": "E", "score": "rewrite"},
           "grpo": {"num_generations": 16, "learning_rate": 1e-6, "beta": 0.008, "max_completion_length": 500, "max_steps": 300,
                    "per_device_train_batch_size": 4, "steps_per_generation": 8}}
    paired = [{"example_id": "x-1", "question": "Q?", "base_cos": 0.5, "base_rewrite": "a", "base_reward": -0.1,
               "policy_rewrite": "b", "policy_reward": 0.2}]
    logged = [{"step": 1, "kind": "best", "reward": 0.3, "question": "Q", "completion": "C"}]
    md = render_report("3b_first", cfg, train, evals, "curves.png", logged, paired)
    assert md.startswith("# GRPO run `3b_first`")
    assert "32 rollouts" in md and "![curves](curves.png)" in md
    assert "## Dev evaluation" in md and "## Before / after on dev questions" in md and "**Trained** (reward +0.2000): b" in md
    assert "step 1, best** (reward +0.3000)" in md


def test_curves_png_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    from mmrqr.train.grpo.report import plot_curves

    train, evals = load_history(_run_dir(tmp_path))
    plot_curves(train, evals, tmp_path / "out" / "curves.png")
    assert (tmp_path / "out" / "curves.png").stat().st_size > 1000


def test_logged_completions_best_and_worst_of_first_and_last_step(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    d = tmp_path / "checkpoints" / "completions"
    d.mkdir(parents=True)
    prompt = "system\nYou are a helpful assistant.\nuser\n<|vision_start|><|image_pad|><|vision_end|>Why?Task: retrieve.\nassistant\n"
    rows = [{"step": 1, "prompt": prompt, "completion": "c1a", "embedding_gain": -0.2, "advantage": -1.0},
            {"step": 1, "prompt": prompt, "completion": "c1b", "embedding_gain": 0.1, "advantage": 1.0},
            {"step": 3, "prompt": prompt, "completion": "c3", "embedding_gain": 0.05, "advantage": 0.0}]
    pq.write_table(pa.Table.from_pylist(rows[:2]), d / "completions_00001.parquet")
    pq.write_table(pa.Table.from_pylist(rows[2:]), d / "completions_00003.parquet")
    assert len(load_completions(tmp_path)) == 3
    ex = completion_examples(load_completions(tmp_path))
    assert [(e["step"], e["kind"], e["completion"]) for e in ex] == [(1, "best", "c1b"), (1, "worst", "c1a"), (3, "best", "c3"), (3, "worst", "c3")]
    assert ex[0]["question"] == "[image]Why?"
    assert question_of("no markers") == "no markers"
    assert completion_examples([]) == []


def test_render_report_full_fine_tuning_has_no_lora_to_mention():
    """A Sol run has policy.lora: null; the header must say so instead of crashing on None.get (eval of run 6, Oct 25, 2026)."""
    from mmrqr.train.grpo.report import render_report

    cfg = {"grpo": {"optim": "adafactor", "learning_rate": 1e-6}, "policy": {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "lora": None}, "reward": {}}
    text = render_report("3b_full", cfg, [], [], None, [], [])
    assert "all weights trained" in text and "adafactor" in text and "LoRA" not in text.split("\n")[2]
