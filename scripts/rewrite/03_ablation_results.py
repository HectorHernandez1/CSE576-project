#!/usr/bin/env python
"""Prompt ablation tables: results/rewrites_ablation/{PROMPTS.md, RESULTS.md}.

Control = v0 (BRIGHT three steps, rewrites in results/rewrites/, read only; their 4B/BM25 evals are read from
there, their 0.6B/8B evals from results/rewrites_ablation/v0/). Variants v1_keep_specifics and v2_no_guessing
live entirely under results/rewrites_ablation/<variant>/<rewriter>/ (v3 = v1 + v2 combined, Oct 3). One table per (variant, rewriter):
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
VARIANTS = ["v0", "v1_keep_specifics", "v2_no_guessing", "v3_keep_specifics_no_guessing"]
TAGS = ["bm25", "dense-Qwen3-Embedding-0.6B", "dense-Qwen3-Embedding-4B", "dense-Qwen3-Embedding-8B"]
MODES = ["replace", "append"]
CAPTIONER = "Qwen2-VL-2B-Instruct"
PAPER_8B = {"knowledge": 68.0, "theorem": 47.3, "negation": 12.0, "design": 67.8, "traffic": 54.2}
ABL = REPO_ROOT / "results" / "rewrites_ablation"
V0 = REPO_ROOT / "results" / "rewrites"

FINDINGS = """\
All numbers below are nDCG@10 (x100), replace mode unless stated; "no-rewrite" is the control table at the top.
The tables are from the clean run of Oct 3, 2026 (GPU otherwise idle, vLLM at 0.75 like the v0 run): v1/v2 rewrites
2B ~3.5 min, 3B ~5.5 min, 7B ~8 min per prompt for all 1,435 queries; each eval pass 0.5-2.5 min (8B slowest). A
first run on Oct 2 (whisper-server holding 4 GB, so a smaller KV cache and one OOM-and-resume) is kept in
`results/rewrites_ablation_run1/` as a repeatability check, see the last paragraph.

**Did v1 (keep specifics) fix design? Partly: it recovers about half the gap, never all of it.** With the 7B and the 8B
retriever design goes 55.2 (v0) to 63.2 (v1), with the 4B 58.8 to 63.9; the 3B gains 5 to 11 and the 2B 11 to 13 on
every dense retriever. But every v1 cell stays below the no-rewrite 8B score (71.3), and the best design cell of the
whole ablation is still v0 / 7B / 0.6B (67.9): the smaller the retriever, the less the rewrite's genericness hurts
(v1 even costs the 7B 4.2 on the 0.6B). Two reasons it cannot fully work: the design query *text* carries almost no
numbers (13 digits in 88 queries; the dimensions are inside the engineering drawing), and the 7B already kept all 13
under v0, so "verbatim" has little to hold on to; and v1 still produces generic FSAE requirement prose (examples.md,
query 9), only shorter (7B mean 741 to 632 tokens). Append mode is where v1 helps design most: 7B/4B 47.4 to 56.4.

**Did v2 (no guessing) reduce hallucination on knowledge? No, not where it matters.** For the 7B against the 8B retriever
the number of queries whose score collapses from >= 50 (original) to 0 (rewrite) is 6 under v0, 4 under v1, 7 under
v2 (of 555); the gains (0 to >= 50) are 17 / 18 / 20. Knowledge nDCG moves 69.6 (v0) to 69.3 (v1) to 68.9 (v2) with
the 8B and 69.2 / 68.5 / 68.3 with the 4B, all within noise, and the Art category (where the painter-name guesses
live) goes 84.7 / 83.2 / 76.2 (original 81.2), i.e. v2 is the worst of the three there. The 3B shows the intended
effect only faintly: catastrophic drops 15 to 11, but gains 13 to 12, net +0.7. The examples explain it: when the 7B
is confident it still names the artist (Bosch, correct, under all three prompts, v2 merely prefixing "if I were
confident ... I would draft"); when it is not, v2 emits "[Artist's Name]" placeholders and glossary terms, which score
0 just like the wrong name did (test_Art_93). On theorem the no-guessing line is ignored outright: all three prompts
end the slope-field question with a boxed differential equation (three different ones). v2 changed the surface form
(7B answer-like phrasing 33 percent to 8 percent of knowledge rewrites by the keyword heuristic, hedging phrases 1
percent to 28 percent), not the retrieval outcome. The one subset where guessing less helps is negation (7B/8B 9.4 to
9.6, 3B/8B 5.3 to 7.0; in append mode v2 / 3B / 8B 12.4 and v1 / 7B / 8B 12.2 are the only rewrite cells above the
no-rewrite 11.1), because an entity list of the image is closer to the gold caption than a reasoning trace is.

**What each variant cost elsewhere.**
- v1 on the 2B: a loss everywhere except design and traffic (knowledge -2 to -6, theorem -1 to -2, negation -2 to -4,
  BM25 the worst hit): the 2B obeys "verbatim" by echoing the prompt and the query and writing less (knowledge mean
  216 to 136 tokens). On the 3B: within +-1.5 except traffic (-1 to -5) and design (+6 to +11). On the 7B: knowledge
  -0.3 (8B) to -4.1 (BM25; shorter rewrites carry fewer matching terms), theorem -0.7 (8B), negation ~0, traffic +0.5
  to +2.2, design +8.0 (8B). v1 also makes the 7B refuse more: on traffic the hedge phrasing goes from 7.5 to 22.5
  percent of queries, and on image-only negation queries it says "no contradictory information" almost always
  (examples 144333, 105014), without changing negation nDCG.
- v2 on the 2B and 3B: small gains on most cells (knowledge/theorem/negation/traffic -0.3 to +2.3 on the dense
  retrievers) plus large design gains (+5 to +17): small rewriters guess badly, so not guessing is a win. On the 7B it
  is a loss: design -12.3 (4B), -11.8 (BM25), -3.2 (0.6B), +0.6 (8B), traffic -0.7 to -1.8, knowledge -0.7 to -1.0,
  theorem within +-0.7; its confident guesses are more often right, and under v2 it declines to commit (design query 9:
  "if you have a specific set of design requirements ... please provide them").

**Best (prompt, rewriter, retriever) per subset** (table below): knowledge v0 / 7B / 8B 69.6 (no-rewrite best 64.8),
theorem v0 / 7B / 8B 51.4 (48.2), negation v2 / 7B / 8B 9.6 (below the no-rewrite 11.1), design v0 / 7B / 0.6B 67.9
(below 71.3; the best 8B cell is v1 / 7B 63.2), traffic v1 / 7B / 8B 54.9 (below 56.9). In append mode the leaders
change only on theorem (v2 / 7B / 8B 50.0) and negation (v2 / 3B / 8B 12.4), while knowledge reaches 70.9 (v0 / 7B /
8B). The 7B is the best rewriter in every cell of both modes; no prompt makes the 2B or 3B beat the original query on
design, negation or traffic.

**v3 = v1 + v2 combined (run Oct 3 after the two above): the effects do not add, they compound the hedging.** For the
7B against the 8B retriever v3 gives knowledge 67.4 (-2.2 vs v0, the worst of the four prompts), theorem 50.8 (-0.6),
negation 10.0 (+0.5, the best rewrite cell but still below the no-rewrite 11.1), design 60.9 (+5.6, less than v1's
+8.0) and traffic 54.7 (+0.3); against the 4B it loses 3.7 on knowledge and 5.2 on design. It inherits v2's knowledge
damage (Art 74.0, catastrophic drops 9 vs 6 under v0) and only part of v1's design gain, because the two instructions
together make the 7B hedge more, not less: hedge phrasing on 19 percent of knowledge rewrites, refusal phrasing on 8
percent of design and 70 percent of negation queries, and the shortest rewrites of the four (235 tokens on knowledge).
The 2B copies both instructions back and collapses on negation (2.0); the 3B gets v1's design gain (+8.4 on 8B) at
-1.6 to -8.2 on traffic. Prediction before the run was "about v1 on design, flat to slightly down on knowledge,
v2's negation gain survives": design came in 2 under v1, knowledge fell more than expected, negation held.

**Decision.** v0 stays the reported row-2 baseline: neither variant is a uniform improvement, and the two target
failure modes are not prompt-fixable with these models. If one prompt had to be picked per rewriter, v1 for the 7B
(design +8 at <= 0.7 cost elsewhere on the 8B retriever) and v2 for the 2B/3B; combining them (v3) is worse than either. For the GRPO stage this says the
reward, not the prompt, has to teach the policy when a confident answer is worth more than an expansion and when the
query's own wording must survive.

**Repeatability.** The Oct 2 and Oct 3 runs used identical prompts, seeds and greedy decoding but a different KV-cache
size and batch composition, and vLLM is not bit-reproducible under that change: only 44-78 percent of the 2B rewrites
are textually identical between runs (more for the 7B). The resulting nDCG cells differ by at most ~1 on knowledge,
theorem and negation and by up to 4.2 on design and traffic (88 and 80 queries), so differences of that size in the
tables above are noise, and every conclusion here held in both runs.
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
