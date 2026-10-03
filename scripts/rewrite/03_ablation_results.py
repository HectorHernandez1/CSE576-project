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
All numbers below are nDCG@10 (x100), replace mode unless stated; "no-rewrite" is the control table at the top.
Timings on the 5090 (Oct 2, 2026): v1/v2 rewrites 2B ~3.5 min, 3B ~5 min, 7B ~8 min per prompt for all 1,435 queries;
each eval pass 0.5-2.5 min (8B slowest). One OOM at the first 2B start (vision-encoder peak with 8 GB of the GPU held
by other processes); the driver now leaves 3 GB headroom and resumed per query, so no rewrite was lost or repeated.

**Did v1 (keep specifics) fix design? Partly: it recovers about half the gap, never all of it.** With the 7B and the 8B
retriever design goes 55.2 (v0) to 62.2 (v1), with the 4B 58.8 to 64.0; the 3B gains 4 to 11 and the 2B 10 to 11 on
every dense retriever. But every v1 cell stays below the no-rewrite 8B score (71.3), and the best design cell of the
whole ablation is still v0 / 7B / 0.6B (67.9), i.e. the smaller the retriever the less the rewrite's genericness hurts.
Two reasons it cannot fully work: the design query *text* carries almost no numbers (13 digits in 88 queries; the
dimensions are inside the engineering drawing), and the 7B already kept all 13 under v0, so "verbatim" has little to
hold on to; and v1 still produces generic FSAE requirement prose (see examples.md, query 9), only shorter (7B mean
741 to 623 tokens). Append mode is where v1 helps design most: 7B/4B 47.4 to 57.8, 7B/8B 45.3 to 50.3.

**Did v2 (no guessing) reduce hallucination on knowledge? No, not where it matters.** For the 7B against the 8B retriever
the number of queries whose score collapses from >= 50 (original) to 0 (rewrite) is 6 under v0, 4 under v1, 7 under
v2 (of 555); the gains (0 to >= 50) are 17 / 21 / 19. Knowledge nDCG moves 69.6 (v0) to 69.3 (v1) to 69.0 (v2) with
the 8B and 69.2 / 68.3 / 68.2 with the 4B, all within noise, and the Art category (where the painter-name guesses
live) goes 84.7 / 82.3 / 78.7 (original 81.2). The 3B shows the intended effect only faintly: catastrophic drops 15 to
11, but gains 13 to 12, net +0.5. The examples explain it: when the 7B is confident it still names the artist (Bosch,
correct, under all three prompts, v2 merely prefixing "if I were confident ... I would draft"); when it is not, v2
emits "[Artist's Name]" placeholders and glossary terms, which score 0 just like the wrong name did (test_Art_93). And
on theorem the no-guessing line is ignored outright: all three prompts end the slope-field question with a boxed
differential equation. v2 changed the surface form (7B answer-like phrasing 33 percent to 8 percent by the keyword
heuristic, hedging 1 percent to 11 percent), not the retrieval outcome. The one subset where guessing less helps is
negation (7B/8B 9.4 to 9.6, 3B/8B 5.3 to 6.9; append v2/3B/8B 12.0 is the only rewrite cell above the no-rewrite
11.1), because an entity list of the image is closer to the gold caption than a reasoning trace is.

**What each variant cost elsewhere.**
- v1 on the 2B: a loss everywhere except design and traffic (knowledge -2 to -7, theorem -0.4 to -2, negation -3 to -4,
  BM25 the worst hit): the 2B obeys "verbatim" by echoing the prompt and the query and writing less (knowledge mean
  216 to 136 tokens). On the 3B: within +-1.5 except traffic (-1 to -4). On the 7B: knowledge -0.3 (8B) to -3.1
  (BM25, shorter rewrites carry fewer matching terms), theorem -1.2 (8B), negation ~0, traffic +0.5 to +2.2, design
  +7.0 (8B). v1 also makes the 7B refuse more on traffic (hedge phrasing 7.5 to 21 percent of queries) and on
  image-only negation queries (examples 144333, 105014), without changing negation nDCG.
- v2 on the 2B and 3B: a small gain almost everywhere (knowledge/theorem/negation/traffic +0.3 to +2.3 on the dense
  retrievers) plus large design gains (+7 to +18): small rewriters guess badly, so not guessing is a win. On the 7B it
  is a loss: design -2.7 (8B), -15.4 (4B), -13.6 (BM25), traffic -1.1 to -3.0, knowledge -0.6 to -1.0, theorem
  within +-0.7; its confident guesses are more often right, and under v2 it declines to commit (design query 9: "if
  you have a specific set of design requirements ... please provide them").

**Best (prompt, rewriter, retriever) per subset** (table below): knowledge v0 / 7B / 8B 69.6 (no-rewrite best 64.8),
theorem v0 / 7B / 8B 51.4 (48.2), negation v2 / 7B / 8B 9.6 (below the no-rewrite 11.1), design v0 / 7B / 0.6B 67.9
(below 71.3; the best 8B cell is v1 / 7B 62.2), traffic v1 / 7B / 8B 54.9 (below 56.9). In append mode the only
change of leader is theorem (v2 / 7B / 8B 49.8) and negation (v2 / 3B / 8B 12.0), while knowledge reaches 70.9 (v0 /
7B / 8B). The 7B is the best rewriter in every cell of both modes; no prompt makes the 2B or 3B beat the original query on
design, negation or traffic.

**Decision.** v0 stays the reported row-2 baseline: neither variant is a uniform improvement, and the two target
failure modes are not prompt-fixable with these models. If one prompt had to be picked per rewriter, v1 for the 7B
(design +7 at <= 1.2 cost elsewhere on the 8B retriever) and v2 for the 2B/3B. For the GRPO stage this says the
reward, not the prompt, has to teach the policy when a confident answer is worth more than an expansion and when the
query's own wording must survive.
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
