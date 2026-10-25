"""Report for one GRPO run: what to show to prove the loop learns.

Pure functions over the files TRL leaves under runs/grpo/<run>/: the metric history in the latest checkpoint's
trainer_state.json (tables + curves), the training completions it logged (completions/*.parquet, one row per
rollout with its reward and advantage), and, when the script generated them, before/after rewrites of dev
questions scored with the reward. `scripts/grpo/04_report_run.py` does the file and GPU work.
"""

from __future__ import annotations

import json
from pathlib import Path

# (log key, column header, format) for the per-step training table and the dev-eval table.
TRAIN_COLUMNS = [
    ("reward", "reward", "{:.4f}"),
    ("reward_std", "reward_std", "{:.4f}"),
    ("reward/base_cos", "base_cos", "{:.3f}"),
    ("reward/rewrite_cos", "rewrite_cos", "{:.3f}"),
    ("reward/empty_frac", "empty", "{:.2f}"),
    ("completions/mean_length", "len", "{:.0f}"),
    ("completions/clipped_ratio", "clipped", "{:.2f}"),
    ("kl", "kl", "{:.4f}"),
    ("loss", "loss", "{:.4f}"),
    ("frac_reward_zero_std", "zero_std", "{:.2f}"),
]
EVAL_COLUMNS = [
    ("eval_reward", "dev reward", "{:.4f}"),
    ("eval_reward_std", "dev reward_std", "{:.4f}"),
    ("eval_reward/empty_frac", "empty", "{:.2f}"),
    ("eval_completions/mean_length", "len", "{:.0f}"),
    ("eval_completions/clipped_ratio", "clipped", "{:.2f}"),
]


# --------------------------------------------------------------------------- metric history


def latest_trainer_state(run_dir: Path) -> Path | None:
    """TRL writes trainer_state.json inside each checkpoint-<step>/; the highest step has the full history."""
    states = sorted((run_dir / "checkpoints").glob("checkpoint-*/trainer_state.json"),
                    key=lambda p: int(p.parent.name.rsplit("-", 1)[1]))
    return states[-1] if states else None


def load_history(run_dir: Path) -> tuple[list[dict], list[dict]]:
    """(training rows, dev-eval rows) of the log history; eval rows are the ones TRL prefixes with `eval_`."""
    state = latest_trainer_state(run_dir)
    if state is None:
        return [], []
    history = json.loads(state.read_text())["log_history"]
    return [h for h in history if "reward" in h], [h for h in history if "eval_reward" in h]


# Retrieval-mode runs log a rank score where cosine runs log a cosine; same table, two columns renamed.
_RANK_FOR_COS = {"reward/base_cos": ("reward/base_rank_score", "base_rank", "{:.3f}"),
                 "reward/rewrite_cos": ("reward/rewrite_rank_score", "rewrite_rank", "{:.3f}")}
TRAIN_COLUMNS_RETRIEVAL = [_RANK_FOR_COS.get(c[0], c) for c in TRAIN_COLUMNS]


def train_columns(rows: list[dict]):
    return TRAIN_COLUMNS_RETRIEVAL if any("reward/base_rank_score" in r for r in rows) else TRAIN_COLUMNS


def pick_rows(rows: list[dict], every: int) -> list[dict]:
    """The first five rows, every `every`-th row, and the last row (a table that fits in a report)."""
    if not rows:
        return []
    keep = set(range(min(5, len(rows)))) | set(range(0, len(rows), max(every, 1))) | {len(rows) - 1}
    return [rows[i] for i in sorted(keep)]


def _cell(row: dict, key: str, fmt: str) -> str:
    v = row.get(key)
    return "" if v is None else fmt.format(v)


def markdown_table(rows: list[dict], columns: list[tuple[str, str, str]]) -> str:
    head = "| step | " + " | ".join(h for _, h, _ in columns) + " |"
    sep = "|---:|" + "|".join("---:" for _ in columns) + "|"
    body = ["| " + str(r.get("step", "")) + " | " + " | ".join(_cell(r, k, f) for k, _, f in columns) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def summary(train: list[dict], evals: list[dict]) -> dict:
    """Headline numbers: first and last training reward, best dev reward and its step, KL and length at the end."""
    if not train:
        return {}
    first, last = train[0], train[-1]
    out = {
        "steps": last.get("step"),
        "reward_first": first.get("reward"),
        "reward_last": last.get("reward"),
        "reward_std_last": last.get("reward_std"),
        "kl_last": last.get("kl"),
        "mean_length_last": last.get("completions/mean_length"),
        "clipped_ratio_last": last.get("completions/clipped_ratio"),
    }
    if evals:
        best = max(evals, key=lambda e: e["eval_reward"])
        out.update(dev_reward_first=evals[0]["eval_reward"], dev_reward_best=best["eval_reward"], dev_best_step=best.get("step"))
    return out


def plot_curves(train: list[dict], evals: list[dict], out_png: Path) -> None:
    """Six panels: reward (+ dev reward), base vs rewrite cosine, KL, completion length + clipped ratio, loss,
    zero-std and empty fractions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in train]

    def series(key):
        return [r.get(key) if r.get(key) is not None else float("nan") for r in train]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    ax = axes[0, 0]
    ax.plot(steps, series("reward"), label="train reward (group mean)")
    std = series("reward_std")
    ax.fill_between(steps, [m - s for m, s in zip(series("reward"), std)], [m + s for m, s in zip(series("reward"), std)], alpha=0.2, label="± reward_std")
    if evals:
        ax.plot([e["step"] for e in evals], [e["eval_reward"] for e in evals], "o-", label="dev reward")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title("reward = cos(rewrite, answer) - cos(caption query, answer)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    if any("reward/base_rank_score" in r for r in train):
        ax.plot(steps, series("reward/base_rank_score"), label="base rank score (caption query)")
        ax.plot(steps, series("reward/rewrite_rank_score"), label="rewrite rank score (mean)")
    else:
        ax.plot(steps, series("reward/base_cos"), label="base_cos (caption query)")
        ax.plot(steps, series("reward/rewrite_cos"), label="rewrite_cos (mean)")
    ax.set_title("cosine to the accepted answer")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.plot(steps, series("kl"))
    ax.set_title("kl to the untrained policy")

    ax = axes[1, 0]
    ax.plot(steps, series("completions/mean_length"), label="mean length (tokens)")
    ax.set_title("completion length")
    ax2 = ax.twinx()
    ax2.plot(steps, series("completions/clipped_ratio"), color="C3", alpha=0.6, label="clipped ratio")
    ax2.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    ax = axes[1, 1]
    ax.plot(steps, series("loss"))
    ax.set_title("loss")

    ax = axes[1, 2]
    ax.plot(steps, series("frac_reward_zero_std"), label="groups with zero reward std")
    ax.plot(steps, series("reward/empty_frac"), label="empty completions")
    ax.set_ylim(0, 1.05)
    ax.set_title("degenerate rollouts (should stay near 0)")
    ax.legend(fontsize=8)

    for a in axes.flat:
        a.set_xlabel("step")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- logged training completions


def load_completions(run_dir: Path) -> list[dict]:
    """Every rollout TRL logged: {step, prompt, completion, <reward name>, advantage}."""
    import pyarrow.parquet as pq

    rows: list[dict] = []
    for f in sorted((run_dir / "checkpoints" / "completions").glob("*.parquet")):
        rows.extend(pq.read_table(f).to_pylist())
    return rows


def question_of(prompt: str) -> str:
    """The question text out of the chat-rendered prompt (drops the system turn and our instruction block)."""
    body = prompt.split("user\n", 1)[1] if "user\n" in prompt else prompt
    body = body.split("Task:", 1)[0]
    return body.replace("<|vision_start|><|image_pad|><|vision_end|>", "[image]").strip()


def completion_examples(rows: list[dict], reward_key: str = "embedding_gain") -> list[dict]:
    """For the first and the last logged step: the best- and worst-rewarded rollout of that step."""
    if not rows:
        return []
    steps = sorted({r["step"] for r in rows})
    out = []
    for step in dict.fromkeys([steps[0], steps[-1]]):
        at = [r for r in rows if r["step"] == step and r.get(reward_key) is not None]
        if not at:
            continue
        best, worst = max(at, key=lambda r: r[reward_key]), min(at, key=lambda r: r[reward_key])
        for kind, r in (("best", best), ("worst", worst)):
            out.append({"step": step, "kind": kind, "reward": float(r[reward_key]), "question": question_of(r["prompt"]),
                        "completion": r["completion"]})
    return out


# --------------------------------------------------------------------------- the report


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def render_report(
    run_name: str,
    cfg: dict,
    train: list[dict],
    evals: list[dict],
    curves_png: str | None,
    logged_examples: list[dict],
    paired_examples: list[dict],
    every: int = 10,
) -> str:
    g, p, r = cfg.get("grpo", {}), cfg.get("policy", {}), cfg.get("reward", {})
    s = summary(train, evals)
    lines = [f"# GRPO run `{run_name}`", ""]
    lines += [
        f"Policy {p.get('model')} {'with LoRA r=' + str(p['lora'].get('r')) + ' on the language layers' if p.get('lora') else 'with all weights trained (full fine-tuning, ' + str(g.get('optim') or 'adamw') + ')'}; reward = {'rank-score (' + str(r.get('rank_fn', 'mrr')) + ') gain' if r.get('score') == 'retrieval' else 'cosine gain'} over the "
        f"caption query under {r.get('embedder')} ({r.get('score')} mode); {g.get('num_generations')} rollouts per question, "
        f"lr {g.get('learning_rate')}, KL beta {g.get('beta')}, {g.get('max_completion_length')} completion tokens, "
        f"{g.get('max_steps')} steps of {g.get('per_device_train_batch_size', 0) * g.get('steps_per_generation', 0)} rollouts.",
        "",
    ]
    if s:
        lines += ["## Summary", ""]
        lines.append(f"- Train reward (group mean) went from {s['reward_first']:.4f} at step 1 to {s['reward_last']:.4f} at step {s['steps']}; "
                     f"reward_std at the end {s['reward_std_last']:.4f}.")
        if "dev_reward_best" in s:
            lines.append(f"- Dev reward: {s['dev_reward_first']:.4f} at the first eval, best {s['dev_reward_best']:.4f} at step {s['dev_best_step']}.")
        lines.append(f"- At the end: kl {s['kl_last']:.4f}, mean completion length {s['mean_length_last']:.0f} tokens, "
                     f"clipped ratio {s['clipped_ratio_last']:.2f}.")
        lines.append("")
    if curves_png:
        lines += ["## Curves", "", f"![curves]({curves_png})", ""]
    if train:
        lines += ["## Training metrics (first steps, every %d, last)" % every, "", markdown_table(pick_rows(train, every), train_columns(train)), ""]
    if evals:
        lines += ["## Dev evaluation (reward on held-out questions)", "", markdown_table(evals, EVAL_COLUMNS), ""]
    if paired_examples:
        lines += ["## Before / after on dev questions", "",
                  "Same question, untrained policy vs trained policy (greedy), each scored with the training reward.", ""]
        for ex in paired_examples:
            lines += [f"### {ex['example_id']}", "", f"**Question:** {_clip(ex['question'], 600)}", "",
                      f"**Caption query score (base_cos):** {ex['base_cos']:.3f}", "",
                      f"**Untrained** (reward {ex['base_reward']:+.4f}): {_clip(ex['base_rewrite'], 900)}", "",
                      f"**Trained** (reward {ex['policy_reward']:+.4f}): {_clip(ex['policy_rewrite'], 900)}", ""]
    if logged_examples:
        lines += ["## Logged rollouts: best and worst of the first and last step", ""]
        for ex in logged_examples:
            lines += [f"- **step {ex['step']}, {ex['kind']}** (reward {ex['reward']:+.4f}) on _{_clip(ex['question'], 200)}_",
                      f"  {_clip(ex['completion'], 600)}", ""]
    return "\n".join(lines).rstrip() + "\n"
