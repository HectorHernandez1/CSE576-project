#!/usr/bin/env python
"""Prompt ablation tables: results/rewrites_ablation/{PROMPTS.md, RESULTS.md}.

Control = v0 (BRIGHT three steps, rewrites in results/rewrites/, read only; their 4B/BM25 evals are read from
there, their 0.6B/8B evals from results/rewrites_ablation/v0/). Variants v1_keep_specifics and v2_no_guessing
live entirely under results/rewrites_ablation/<variant>/<rewriter>/. One table per (variant, rewriter):
rows = retrievers (+ paper reference), columns = subsets, cells = nDCG@10 / Recall@100 (x100).
FINDINGS below is written by hand once the numbers are in; everything else is generated.

    uv run python scripts/rewrite/03_ablation_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, load_config

SUBSETS = ["knowledge", "theorem", "negation", "design", "traffic"]
REWRITERS = ["Qwen2-VL-2B-Instruct", "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct"]
VARIANTS = ["v0", "v1_keep_specifics", "v2_no_guessing"]
TAGS = ["bm25", "dense-Qwen3-Embedding-0.6B", "dense-Qwen3-Embedding-4B", "dense-Qwen3-Embedding-8B"]
MODES = ["replace", "append"]
CAPTIONER = "Qwen2-VL-2B-Instruct"
PAPER_8B = {"knowledge": 68.0, "theorem": 47.3, "negation": 12.0, "design": 67.8, "traffic": 54.2}
ABL = REPO_ROOT / "results" / "rewrites_ablation"
V0 = REPO_ROOT / "results" / "rewrites"

FINDINGS = """\
(findings pending: the driver is still running)
"""


def label(tag: str) -> str:
    return "BM25 (captions)" if tag == "bm25" else tag.removeprefix("dense-")


def short(rw: str) -> str:
    return rw.removesuffix("-Instruct")


def read_metrics(path: Path) -> dict | None:
    if not path.exists():
        return None
    all_ = json.loads(path.read_text())["by_category"]["all"]
    return {"ndcg": 100 * all_["ndcg_cut_10"], "recall": 100 * all_["recall_100"], "n": all_["n_queries"]}


def base_metrics(subset: str, tag: str) -> dict | None:
    return read_metrics(REPO_ROOT / "results" / CAPTIONER / subset / tag / "metrics.json")


def metrics(variant: str, rw: str, mode: str, subset: str, tag: str) -> dict | None:
    m = read_metrics(ABL / variant / rw / f"eval-{mode}" / subset / tag / "metrics.json")
    if m is None and variant == "v0":
        m = read_metrics(V0 / rw / f"eval-{mode}" / subset / tag / "metrics.json")
    return m


def cell(m: dict | None) -> str:
    return f"{m['ndcg']:.1f} / {m['recall']:.1f}" if m else "pending"


def table(get) -> list[str]:
    lines = ["| retriever | " + " | ".join(SUBSETS) + " |", "|---|" + "---:|" * len(SUBSETS)]
    for tag in TAGS:
        lines.append(f"| {label(tag)} | " + " | ".join(cell(get(s, tag)) for s in SUBSETS) + " |")
    lines.append("| paper: Qwen3-Embedding-8B (no rewrite, reference) | " + " | ".join(f"~{PAPER_8B[s]:.1f}" for s in SUBSETS) + " |")
    lines.append("")
    return lines


def variant_tables(mode: str, level: str = "###") -> list[str]:
    out = []
    for v in VARIANTS:
        for rw in REWRITERS:
            out.append(f"{level} {v} / {short(rw)} ({mode})")
            out.append("")
            out += table(lambda s, tag, v=v, rw=rw: metrics(v, rw, mode, s, tag))
    return out


def delta_table(variant: str, mode: str = "replace") -> list[str]:
    """nDCG@10 change of `variant` vs v0, same rewriter and retriever."""
    lines = [f"| {variant} minus v0, nDCG@10 ({mode}) | " + " | ".join(SUBSETS) + " |", "|---|" + "---:|" * len(SUBSETS)]
    for rw in REWRITERS:
        for tag in TAGS:
            cells = []
            for s in SUBSETS:
                a, b = metrics(variant, rw, mode, s, tag), metrics("v0", rw, mode, s, tag)
                cells.append(f"{a['ndcg'] - b['ndcg']:+.1f}" if a and b else "pending")
            lines.append(f"| {short(rw)} / {label(tag)} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def best_table(mode: str = "replace") -> list[str]:
    lines = [f"| subset | best (prompt, rewriter, retriever), {mode} | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |",
             "|---|---|---:|---|---:|"]
    for s in SUBSETS:
        cands = [(metrics(v, rw, mode, s, tag), v, rw, tag) for v in VARIANTS for rw in REWRITERS for tag in TAGS]
        cands = [c for c in cands if c[0]]
        base = [(base_metrics(s, tag), tag) for tag in TAGS]
        base = [b for b in base if b[0]]
        if not cands or not base:
            lines.append(f"| {s} | pending | | | |")
            continue
        m, v, rw, tag = max(cands, key=lambda c: (c[0]["ndcg"], c[0]["recall"]))
        bm, btag = max(base, key=lambda b: (b[0]["ndcg"], b[0]["recall"]))
        lines.append(f"| {s} | {v}, {short(rw)}, {label(tag)} | {cell(m)} | {label(btag)} | {cell(bm)} |")
    lines.append("")
    return lines


def write_prompts(cfg: dict) -> None:
    rw = cfg["rewrite"]
    templates = {"v0": rw["prompt_template"], **rw["prompts"]}
    out = ["# Prompt ablation: the three prompts", "",
           "Exact text handed to the rewriter after the query's images and text (chat template, user turn). `{task}` is the "
           "subset's task line (MRMR Table 6 instruction, prefixed with `Task:`). v0 is `rewrite.prompt_template` in "
           "`configs/index.yaml` (the control, unchanged); v1/v2 are `rewrite.prompts.<name>`. Decoding: greedy, max 1,024 "
           "new tokens, query images at full resolution.", ""]
    for name, tpl in templates.items():
        out += [f"## {name}", "", "Template:", "", "```", tpl.rstrip(), "```", "", "Final text per subset:", ""]
        for s in SUBSETS:
            out += [f"**{s}**", "", "```", tpl.format(task=rw["tasks"][s]).strip(), "```", ""]
    (ABL / "PROMPTS.md").write_text("\n".join(out))


def write_results() -> None:
    out = ["# Prompt ablation for prompted-VLM query rewriting (Oct 2, 2026)", "",
           "Three prompts (see `PROMPTS.md`): **v0** = BRIGHT's three steps (control, the row-2 baseline in the README; its "
           "rewrites are the ones in `results/rewrites/`), **v1_keep_specifics** = v0 plus \"keep every number, name, "
           "measurement, and technical term from the original query verbatim\", **v2_no_guessing** = v0 with step (3) "
           "replaced by \"draft the answer only if confident; otherwise do not guess a name or fact, list the concepts, terms "
           "and entities a relevant document would contain\". Three rewriters (Qwen2-VL-2B, Qwen2.5-VL-3B, Qwen2.5-VL-7B, "
           "greedy, 1,024 new tokens, full-resolution query images), four retrievers over the same Qwen2-VL-2B caption index "
           "(BM25, Qwen3-Embedding-0.6B / 4B / 8B). Cells are nDCG@10 / Recall@100 (x100), top-100 candidates. **Replace** "
           "mode (the rewrite is the query, the paper's setting) is the main result; **append** mode (original text + "
           "query-image captions, then the rewrite) is in the appendix. Metrics: "
           "`results/rewrites_ablation/<variant>/<rewriter>/eval-<mode>/<subset>/<retriever>/metrics.json` (v0's 4B and BM25 "
           "are in `results/rewrites/<rewriter>/eval-<mode>/`). Rewrites: `results/rewrites_ablation/<variant>/<rewriter>/<subset>.jsonl`.",
           "", "## Control: no rewrite (original query + captions, README stage-2 table)", ""]
    out += table(base_metrics)
    out += ["## Replace mode (main result)", ""]
    out += variant_tables("replace")
    out += ["## Findings", ""]
    out += [FINDINGS.rstrip(), ""]
    out += ["### Change vs v0 (same rewriter and retriever, replace mode)", ""]
    for v in VARIANTS[1:]:
        out += delta_table(v)
    out += ["### Best (prompt, rewriter, retriever) per subset", ""]
    out += best_table("replace")
    out += best_table("append")
    out += ["## Appendix: append mode", ""]
    out += variant_tables("append")
    (ABL / "RESULTS.md").write_text("\n".join(out).rstrip() + "\n")


def main() -> None:
    cfg = load_config()
    ABL.mkdir(parents=True, exist_ok=True)
    write_prompts(cfg)
    write_results()
    print(f"wrote {ABL / 'PROMPTS.md'} and {ABL / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
