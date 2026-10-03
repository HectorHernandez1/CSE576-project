#!/usr/bin/env python
"""Write results/rewrites_ablation/examples.md: the same ten queries as results/rewrites/examples.md (per subset,
the query where v0 rewriting helped most and the one where it hurt most), showing the Qwen2.5-VL-7B rewrite under
prompts v0 / v1_keep_specifics / v2_no_guessing side by side, each with its nDCG@10 against Qwen3-Embedding-8B
(replace mode) and a flag line: answers instead of expands (keyword heuristic from 02_examples.py), refuses, or
drops specifics (numbers from the original query text missing from the rewrite). REVIEWED overrides the heuristics.

    uv run python scripts/rewrite/04_ablation_examples.py
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import render_image
from mmrqr.index.captioning import CaptionCache
from mmrqr.rewrite.rewrites import load_rewrites

_spec = importlib.util.spec_from_file_location("ex02", Path(__file__).with_name("02_examples.py"))
ex02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex02)

SUBSETS = ["knowledge", "theorem", "negation", "design", "traffic"]
QUERIES = {  # (helped, hurt) under v0, from results/rewrites/examples.md
    "knowledge": ("validation_Art_15", "test_Art_93"),
    "theorem": ("test_Energy_and_Power_28", "test_Math_215"),
    "negation": ("144333", "105014"),
    "design": ("9", "76"),
    "traffic": ("38", "78"),
}
VARIANTS = ["v0", "v1_keep_specifics", "v2_no_guessing"]
REWRITER = "Qwen2.5-VL-7B-Instruct"
CAPTIONER = "Qwen2-VL-2B-Instruct"
TAG = "dense-Qwen3-Embedding-8B"
MODE = "replace"
ABL = REPO_ROOT / "results" / "rewrites_ablation"
V0 = REPO_ROOT / "results" / "rewrites"
REFUSAL_RE = re.compile(
    r"(?i)(\b(cannot|can't|unable to|not possible to|impossible to) (determine|identify|answer|provide|find)|"
    r"\bno (contradiction|contradictory|discrepanc|violation)|does not (contain|provide) (any|enough|sufficient)|"
    r"not (enough|sufficient) (information|detail)|I (do not|don't) (know|have enough))"
)
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
# Reviewed by eye (Oct 2, 2026). Keyed by (subset, query id, variant); None removes a heuristic flag.
REVIEWED: dict[tuple[str, str, str], str | None] = {}


def per_query_ndcg(variant: str, subset: str) -> dict[str, float]:
    path = ABL / variant / REWRITER / f"eval-{MODE}" / subset / TAG / "metrics.json"
    m = json.loads(path.read_text())
    return {q: v["ndcg_cut_10"] for q, v in m["per_query"].items()}


def rewrites_for(variant: str, subset: str) -> dict[str, str]:
    root = V0 if variant == "v0" else ABL / variant
    return load_rewrites(root / REWRITER / f"{subset}.jsonl")


def flags(text: str, q: dict) -> list[str]:
    out = []
    a = ex02.flag_answer(text, q.get("options"))
    if a:
        out.append(a)
    if REFUSAL_RE.search(text):
        out.append("refuses / says there is nothing to find (refusal phrasing)")
    nums = [n for n in NUM_RE.findall(q.get("text") or "") if n not in ("1", "2", "3")]  # skip <image N> indices
    if nums:
        missing = [n for n in dict.fromkeys(nums) if n not in text]
        if missing:
            out.append(f"drops specifics: {len(missing)}/{len(dict.fromkeys(nums))} numbers from the query are missing "
                       f"({', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''})")
        else:
            out.append(f"keeps all {len(dict.fromkeys(nums))} numbers from the query")
    return out


def main() -> None:
    cfg = load_config()
    data_dir = cfg["paths"]["data_dir"]
    captions = CaptionCache(cfg["paths"]["artifacts_dir"] / "captions" / CAPTIONER / "captions.jsonl").captions
    base_dir = cfg["paths"]["results_dir"] / CAPTIONER
    out = [
        "# Prompt ablation: examples (Qwen2.5-VL-7B, prompts v0 / v1 / v2)",
        "",
        f"The same ten queries as `results/rewrites/examples.md` (per subset, the query where v0 rewriting helped nDCG@10 "
        f"most and the one where it hurt most). For each, the {REWRITER} rewrite under the three prompts, with nDCG@10 x100 "
        f"against {TAG.removeprefix('dense-')} in {MODE} mode (the original query's score is shown for reference). Rewrites "
        f"longer than {ex02.MAX_CHARS} characters are clipped. The **flag** line marks rewrites that answer the question "
        "instead of expanding it, refuse, or drop the query's numbers (heuristics in scripts/rewrite/04_ablation_examples.py, "
        "then reviewed by eye; REVIEWED holds the corrections).",
        "",
    ]
    for subset in SUBSETS:
        _, queries, _ = load_subset(data_dir, subset)
        by_id = {str(q["id"]): q for q in queries}
        base = {q: v["ndcg_cut_10"] for q, v in json.loads((base_dir / subset / TAG / "metrics.json").read_text())["per_query"].items()}
        scores = {v: per_query_ndcg(v, subset) for v in VARIANTS}
        texts = {v: rewrites_for(v, subset) for v in VARIANTS}
        out += [f"## {subset}", ""]
        for kind, qid in zip(("helped", "hurt"), QUERIES[subset]):
            q = by_id[qid]
            cat = q.get("category") or subset
            per = " / ".join(f"{v} {100 * scores[v][qid]:.1f}" for v in VARIANTS)
            out.append(f"### v0 rewrite {kind} (4B): `{qid}` ({cat}), nDCG@10 vs 8B: original {100 * base[qid]:.1f} -> {per}")
            out.append("")
            out.append(f"**Original query text:** {q.get('text') or '(image only)'}")
            out.append("")
            caps = [render_image(int(im["n"]), captions.get(im["sha1"]), cfg["text_assembly"]["image_template"]) for im in q.get("images", [])]
            out.append("**Query image caption(s):** " + (" ".join(caps) if caps else "(no image)"))
            out.append("")
            for v in VARIANTS:
                text = texts[v].get(qid, "")
                key = (subset, qid, v)
                fl = [REVIEWED[key]] if key in REVIEWED and REVIEWED[key] else ([] if key in REVIEWED else flags(text, q))
                out.append(f"**{v}** ({100 * scores[v][qid]:.1f}, {len(text.split())} words):" + (f" **flag: {'; '.join(fl)}**" if fl else ""))
                out.append("")
                out.append(ex02.quote(ex02.clip(text)))
                out.append("")
    path = ABL / "examples.md"
    path.write_text("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
