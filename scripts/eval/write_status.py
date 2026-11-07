#!/usr/bin/env python
"""Maintain STATUS.md (what finished, what is running, nDCG@10 so far), the full result tables in docs/results.md
and the headline tables in README.md.

State lives in logs/steps.json: {"done": [...], "failed": [...], "running": str | null}.

    uv run python scripts/eval/write_status.py --set-running "knowledge: download"
    uv run python scripts/eval/write_status.py --mark-done "knowledge: download"
    uv run python scripts/eval/write_status.py --mark-failed "knowledge: download"
    uv run python scripts/eval/write_status.py            # just re-render from results/
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, load_config

SUBSETS = ["knowledge", "theorem", "negation", "design", "traffic"]
# MRMR Table 3, Qwen3-Embedding-8B row (nDCG@10). Knowledge/theorem are means of their four categories.
PAPER_8B = {"knowledge": 68.0, "theorem": 47.3, "negation": 12.0, "design": 67.8, "traffic": 54.2}
MARK_START, MARK_END = "<!-- results:start -->", "<!-- results:end -->"
RW_START, RW_END = "<!-- rewrite-results:start -->", "<!-- rewrite-results:end -->"
RW_HEAD_START, RW_HEAD_END = "<!-- rewrite-headline:start -->", "<!-- rewrite-headline:end -->"
# Prompted-VLM rewriting (box 3 baseline): rows in this order, retrievers shown, and the original-query row.
REWRITERS = ["Qwen2-VL-2B-Instruct", "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct"]
REWRITE_RETRIEVERS = ["dense-Qwen3-Embedding-4B", "bm25"]
# Replace (the rewrite is the query, the paper's setting) is the headline. Append (original query + captions, then
# the rewrite) is scored for every trained policy since Nov 7, 2026 (03_eval_policy.sh, 8B and BM25) and shown in
# the full table wherever it was measured; the untrained 3B's append row (68.5 knowledge under the 8B) is the bar.
REWRITE_MODES = ["replace", "append"]
HEADLINE_MODES = ["replace"]
# The README shows the main rewriters and selected GRPO/VGPO runs; docs/results.md shows all found results.
HEADLINE_REWRITERS = ["Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct"]
HEADLINE_GRPO_RUNS = ["3b_len", "3b_full", "3b_full_len", "3b_full_len_lr5e-6", "3b_full_len200", "3b_full_retr"]   # the desktop holder and the Sol full-weight runs
HEADLINE_VGPO_RUNS = ["vgpo_trl_sol_full", "vgpo_trl_sol_seed1"]   # run 18 and its second seed
BASE_CAPTIONER = "Qwen2-VL-2B-Instruct"
# MRMR Appendix F.3, Tables 9 and 10 (nDCG@10 of two *multimodal* retrievers on raw images, no captions);
# knowledge/theorem are means of the four category groups printed there. Only those two subsets were run.
PAPER_REWRITE = {
    "GME-Qwen2-VL": {
        "original": {"knowledge": (54.3 + 40.1 + 46.8 + 45.6) / 4, "theorem": (28.8 + 36.0 + 30.2 + 45.1) / 4},
        "Qwen2-VL-2B": {"knowledge": (64.9 + 49.6 + 64.6 + 48.9) / 4, "theorem": (23.5 + 36.5 + 31.5 + 48.3) / 4},
        "Qwen2.5-VL-72B": {"knowledge": (76.9 + 61.8 + 77.0 + 72.2) / 4, "theorem": (33.3 + 36.9 + 32.7 + 55.0) / 4},
    },
    "Ops-MM-Embedding": {
        "original": {"knowledge": (79.3 + 52.5 + 70.0 + 67.8) / 4, "theorem": (27.7 + 39.5 + 30.1 + 52.3) / 4},
        "Qwen2-VL-2B": {"knowledge": (77.2 + 45.7 + 67.1 + 58.0) / 4, "theorem": (24.7 + 35.6 + 29.5 + 50.2) / 4},
        "Qwen2.5-VL-72B": {"knowledge": (80.5 + 55.9 + 73.1 + 64.6) / 4, "theorem": (31.8 + 39.4 + 35.3 + 53.9) / 4},
    },
}


def load_steps(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"done": [], "failed": [], "running": None}


def collect_results(results_dir: Path) -> dict[str, dict[str, dict[str, dict]]]:
    """captioner -> retriever tag -> subset -> {'ndcg': .., 'recall': .., 'n': ..}"""
    out: dict = {}
    for metrics in sorted(results_dir.glob("*/*/*/metrics.json")):
        tag_dir = metrics.parent
        subset, captioner = tag_dir.parent.name, tag_dir.parent.parent.name
        m = json.loads(metrics.read_text())
        all_ = m["by_category"]["all"]
        out.setdefault(captioner, {}).setdefault(m["retriever"], {})[subset] = {
            "ndcg": 100 * all_["ndcg_cut_10"],
            "recall": 100 * all_["recall_100"],
            "n": all_["n_queries"],
        }
    return out


def collect_rewrite_results(results_dir: Path) -> dict[str, dict[str, dict[str, dict[str, dict]]]]:
    """rewriter -> mode -> retriever tag -> subset -> {'ndcg', 'recall', 'n'}  (results/rewrites/<rewriter>/eval-<mode>/<subset>/<tag>/)"""
    out: dict = {}
    for metrics in sorted((results_dir / "rewrites").glob("*/eval-*/*/*/metrics.json")):
        tag_dir = metrics.parent
        subset, mode_dir, rewriter = tag_dir.parent.name, tag_dir.parent.parent.name, tag_dir.parent.parent.parent.name
        m = json.loads(metrics.read_text())
        all_ = m["by_category"]["all"]
        out.setdefault(rewriter, {}).setdefault(mode_dir.removeprefix("eval-"), {}).setdefault(m["retriever"], {})[subset] = {
            "ndcg": 100 * all_["ndcg_cut_10"], "recall": 100 * all_["recall_100"], "n": all_["n_queries"]}
    # GRPO policies (scripts/grpo/03_eval_policy.sh): results/grpo/<run>/rewrites/merged/eval-<mode>/<subset>/<tag>/
    for metrics in sorted((results_dir / "grpo").glob("*/rewrites/merged/eval-*/*/*/metrics.json")):
        tag_dir = metrics.parent
        subset, mode_dir = tag_dir.parent.name, tag_dir.parent.parent.name
        run = tag_dir.parent.parent.parent.parent.parent.name
        m = json.loads(metrics.read_text())
        all_ = m["by_category"]["all"]
        out.setdefault(f"GRPO {run}", {}).setdefault(mode_dir.removeprefix("eval-"), {}).setdefault(m["retriever"], {})[subset] = {
            "ndcg": 100 * all_["ndcg_cut_10"], "recall": 100 * all_["recall_100"], "n": all_["n_queries"]}
    # TRL VGPO policies use the same rewrite/evaluation layout, nested under results/vgpo/trl/<run>/.
    for metrics in sorted((results_dir / "vgpo" / "trl").glob("*/rewrites/merged/eval-*/*/*/metrics.json")):
        tag_dir = metrics.parent
        subset, mode_dir = tag_dir.parent.name, tag_dir.parent.parent.name
        run = tag_dir.parent.parent.parent.parent.parent.name
        m = json.loads(metrics.read_text())
        all_ = m["by_category"]["all"]
        out.setdefault(f"VGPO TRL {run}", {}).setdefault(mode_dir.removeprefix("eval-"), {}).setdefault(m["retriever"], {})[subset] = {
            "ndcg": 100 * all_["ndcg_cut_10"], "recall": 100 * all_["recall_100"], "n": all_["n_queries"]}
    return out


def _cell(r: dict | None) -> str:
    return f"{r['ndcg']:.1f} / {r['recall']:.1f}" if r else "pending"


def rewrite_table(base: dict[str, dict[str, dict[str, dict]]], rewrites: dict, *, rewriters: list[str] = REWRITERS,
                  grpo_runs: list[str] | None = None, vgpo_runs: list[str] | None = None,
                  modes: list[str] = REWRITE_MODES, paper: bool = True) -> str:
    """Second results table: query rewriting (prompted VLMs and trained GRPO/VGPO policies), per retriever.

    `rewriters` are shown in that order ("pending" when unscored in replace mode); GRPO and VGPO rows are all found
    unless their run lists are given. A row for a mode other than replace appears only where it was scored. The
    README gets the headline version (replace only); docs/results.md gets all discovered rows in every mode."""
    intro = (f"nDCG@10 / Recall@100 (x100). Same index as above (captions from {BASE_CAPTIONER}); the stage-1 "
             "rewrite *replaces* the original query (the paper's setting)")
    if "append" in modes:
        intro += ("; `(append)` rows keep the original query and captions and add the rewrite after them (8B and BM25 "
                  "only; scored for every trained policy since Nov 7, 2026, earlier runs where archived)")
    lines = [intro + ". Rewriter prompt: BRIGHT's three steps "
             "(identify the problem, reason about the relevant documents, draft an answer), greedy, max 1,024 new tokens.",
             ""]
    # Retrievers: the configured ones, then any other rewriter was scored with (the 8B index for trained policies).
    extra_tags = sorted({tag for rw in rewrites.values() for mode in rw.values() for tag in mode} - set(REWRITE_RETRIEVERS))
    if grpo_runs is None:
        grpo_rows = [rw for rw in rewrites if rw.startswith("GRPO ")]
    else:
        grpo_rows = [f"GRPO {run}" for run in grpo_runs if f"GRPO {run}" in rewrites]
    if vgpo_runs is None:
        vgpo_rows = [rw for rw in rewrites if rw.startswith("VGPO TRL ")]
    else:
        vgpo_rows = [f"VGPO TRL {run}" for run in vgpo_runs if f"VGPO TRL {run}" in rewrites]
    for tag in REWRITE_RETRIEVERS + extra_tags:
        lines.append(f"| {label(tag)}, query = | " + " | ".join(SUBSETS) + " |")
        lines.append("|---|" + "---:|" * len(SUBSETS))
        base_tag = base.get(BASE_CAPTIONER, {}).get(tag, {})
        lines.append("| original query (no rewrite) | " + " | ".join(_cell(base_tag.get(s)) for s in SUBSETS) + " |")
        for rw in rewriters + grpo_rows + vgpo_rows:
            for mode in modes:
                per = rewrites.get(rw, {}).get(mode, {}).get(tag, {})
                if not per and (tag in extra_tags or mode != "replace"):
                    continue  # extra retrievers and non-replace modes get a row only where they were scored
                if not per and rw not in rewrites:
                    lines.append(f"| {rw.removesuffix('-Instruct')} ({mode}) | " + " | ".join("pending" for _ in SUBSETS) + " |")
                    continue
                lines.append(f"| {rw.removesuffix('-Instruct')} ({mode}) | " + " | ".join(_cell(per.get(s)) for s in SUBSETS) + " |")
        lines.append("")
    if not paper:
        return "\n".join(lines).rstrip() + "\n"
    lines.append("Paper reference (MRMR Appendix F.3, Tables 9-10): nDCG@10 of two multimodal retrievers over raw "
                 "images (no captions), original query vs. rewrite *replacing* it; knowledge/theorem only, means of "
                 "the four category groups printed there.")
    lines.append("")
    lines.append("| paper: retriever / query | knowledge | theorem |")
    lines.append("|---|---:|---:|")
    for retriever, rows in PAPER_REWRITE.items():
        for query, vals in rows.items():
            lines.append(f"| {retriever} / {query} | {vals['knowledge']:.1f} | {vals['theorem']:.1f} |")
    return "\n".join(lines).rstrip() + "\n"


def label(tag: str) -> str:
    if tag == "bm25":
        return "BM25 (captions)"
    return tag.removeprefix("dense-")


def results_table(results: dict[str, dict[str, dict[str, dict]]]) -> str:
    lines = []
    for captioner, by_tag in results.items():
        lines.append(f"nDCG@10 / Recall@100 (x100), captions from {captioner}, top-100 candidates. "
                     "Paper reference: Qwen3-Embedding-8B row of MRMR Table 3 (nDCG@10; knowledge and "
                     "theorem are means of their four categories; negation uses a different metric there).")
        lines.append("")
        lines.append("| retriever | " + " | ".join(SUBSETS) + " |")
        lines.append("|---|" + "---:|" * len(SUBSETS))
        order = sorted(by_tag, key=lambda t: (t != "bm25", t))
        for tag in order:
            cells = []
            for s in SUBSETS:
                r = by_tag[tag].get(s)
                cells.append(f"{r['ndcg']:.1f} / {r['recall']:.1f}" if r else "pending")
            lines.append(f"| {label(tag)} | " + " | ".join(cells) + " |")
        lines.append("| paper: Qwen3-Embedding-8B | " + " | ".join(f"~{PAPER_8B[s]:.1f}" for s in SUBSETS) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_status(steps: dict, table: str, rw_table: str) -> str:
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    lines = [f"# Status (updated {now})", ""]
    lines.append("## Running")
    lines.append(f"- {steps['running']}" if steps.get("running") else "- nothing")
    lines.append("")
    if steps.get("failed"):
        lines.append("## Failed")
        lines += [f"- {s}" for s in steps["failed"]]
        lines.append("")
    lines.append("## Finished")
    lines += [f"- {s}" for s in steps.get("done", [])] or ["- nothing yet"]
    lines.append("")
    lines.append("## Results so far (stage 2 only: original query + captions)")
    lines.append("")
    lines.append(table)
    lines.append("## Results so far (query rewriting: prompted and trained policies)")
    lines.append("")
    lines.append(rw_table)
    lines.append("Per-category and per-query numbers: `results/<captioner>/<subset>/<retriever>/metrics.json`, "
                 "`results/rewrites/<rewriter>/eval-<mode>/<subset>/<retriever>/metrics.json`, "
                 "`results/grpo/<run>/rewrites/merged/eval-<mode>/<subset>/<retriever>/metrics.json`, and "
                 "`results/vgpo/trl/<run>/rewrites/merged/eval-<mode>/<subset>/<retriever>/metrics.json`. "
                 "Logs: `logs/`.")
    return "\n".join(lines) + "\n"


def patch_markers(path: Path, blocks: list[tuple[str, str, str]]) -> None:
    """Replace what sits between each (start, end) marker pair in `path` with the body; missing pairs are skipped."""
    text = path.read_text()
    for start, end, body in blocks:
        if start in text and end in text:
            pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.DOTALL)
            text = pattern.sub(lambda _m: f"{start}\n{body}{end}", text)
    path.write_text(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set-running", default=None)
    p.add_argument("--mark-done", default=None)
    p.add_argument("--mark-failed", default=None)
    p.add_argument("--config", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)

    steps_path = REPO_ROOT / "logs" / "steps.json"
    steps_path.parent.mkdir(exist_ok=True)
    steps = load_steps(steps_path)
    stamp = datetime.now().strftime("%m-%d %H:%M")
    if args.set_running:
        steps["running"] = f"{args.set_running} (since {stamp})"
    if args.mark_done:
        steps["done"].append(f"{args.mark_done} ({stamp})")
        steps["running"] = None
    if args.mark_failed:
        steps["failed"].append(f"{args.mark_failed} ({stamp}), see logs/")
        steps["running"] = None
    steps_path.write_text(json.dumps(steps, indent=2))

    base = collect_results(cfg["paths"]["results_dir"])
    rewrites = collect_rewrite_results(cfg["paths"]["results_dir"])
    table = results_table(base)
    rw_table = rewrite_table(base, rewrites)
    rw_headline = rewrite_table(base, rewrites, rewriters=HEADLINE_REWRITERS, grpo_runs=HEADLINE_GRPO_RUNS,
                                vgpo_runs=HEADLINE_VGPO_RUNS, modes=HEADLINE_MODES, paper=False)
    (REPO_ROOT / "STATUS.md").write_text(render_status(steps, table, rw_table))
    patch_markers(REPO_ROOT / "docs" / "results.md", [(MARK_START, MARK_END, table), (RW_START, RW_END, rw_table)])
    patch_markers(REPO_ROOT / "README.md", [(MARK_START, MARK_END, table), (RW_HEAD_START, RW_HEAD_END, rw_headline)])
    print((REPO_ROOT / "STATUS.md").read_text())


if __name__ == "__main__":
    main()
