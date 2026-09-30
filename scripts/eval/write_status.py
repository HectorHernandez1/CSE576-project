#!/usr/bin/env python
"""Maintain STATUS.md (what finished, what is running, nDCG@10 so far) and the README results table.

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


def render_status(steps: dict, table: str) -> str:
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
    lines.append("Per-category and per-query numbers: `results/<captioner>/<subset>/<retriever>/metrics.json`. "
                 "Logs: `logs/`.")
    return "\n".join(lines) + "\n"


def patch_readme(readme: Path, table: str) -> None:
    text = readme.read_text()
    if MARK_START not in text or MARK_END not in text:
        return
    pattern = re.compile(re.escape(MARK_START) + ".*?" + re.escape(MARK_END), re.DOTALL)
    readme.write_text(pattern.sub(f"{MARK_START}\n{table}{MARK_END}", text))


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

    table = results_table(collect_results(cfg["paths"]["results_dir"]))
    (REPO_ROOT / "STATUS.md").write_text(render_status(steps, table))
    patch_readme(REPO_ROOT / "README.md", table)
    print((REPO_ROOT / "STATUS.md").read_text())


if __name__ == "__main__":
    main()
