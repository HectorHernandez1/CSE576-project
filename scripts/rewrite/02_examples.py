#!/usr/bin/env python
"""Write results/rewrites/examples.md: per subset, one query where prompted rewriting helped nDCG@10 and one
where it hurt (mean change over the rewriters, replace mode, Qwen3-Embedding-4B dense), showing the original
query, its image caption(s) and the 2B / 3B / 7B rewrites. Rewrites that answer the question instead of
expanding it are flagged by a keyword heuristic (see ANSWER_RE); review the flags by eye.

    uv run python scripts/rewrite/02_examples.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import render_image
from mmrqr.index.captioning import CaptionCache
from mmrqr.rewrite.rewrites import load_rewrites

SUBSETS = ["knowledge", "theorem", "negation", "design", "traffic"]
REWRITERS = ["Qwen2-VL-2B-Instruct", "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct"]
CAPTIONER = "Qwen2-VL-2B-Instruct"
TAG = "dense-Qwen3-Embedding-4B"
MODE = "replace"
MAX_CHARS = 1500
ANSWER_RE = re.compile(
    r"(?i)(the (correct |final )?answer (is|to the (query|problem|question) is)|\banswer:|final answer|"
    r"correct (answer|option|statement|choice) is|therefore,? the \w+ (is|was|would be)|\bis \*\*[A-Z][^*]+\*\*)"
)
# Reviewed by eye on Oct 1, 2026 (Hector asked for the flags). Keyed by (subset, query id, rewriter);
# None removes a heuristic flag. Categories: answers / refuses / degenerate.
REVIEWED = {
    ("knowledge", "validation_Art_15", "Qwen2.5-VL-7B-Instruct"): "answers the question (names Hieronymus Bosch; correct, and the name is what retrieves the gold document)",
    ("knowledge", "test_Art_93", "Qwen2-VL-2B-Instruct"): "answers the question (attributes it to John Lavery; wrong)",
    ("knowledge", "test_Art_93", "Qwen2.5-VL-3B-Instruct"): "answers the question (one sentence naming George Lambert; wrong, nothing else to match on)",
    ("knowledge", "test_Art_93", "Qwen2.5-VL-7B-Instruct"): "answers the question (Frank Cadogan Cowper and an invented title; wrong)",
    ("theorem", "test_Energy_and_Power_28", "Qwen2-VL-2B-Instruct"): "degenerate: repeats one sentence until the 1,024-token cap (still retrieves the gold theorem)",
    ("theorem", "test_Math_215", "Qwen2-VL-2B-Instruct"): "answers the question (dy/dx = k; wrong)",
    ("theorem", "test_Math_215", "Qwen2.5-VL-3B-Instruct"): "answers the question (\"first-order linear\"; vague)",
    ("theorem", "test_Math_215", "Qwen2.5-VL-7B-Instruct"): "answers the question (works toward a specific equation from an invented reading of the plot)",
    ("negation", "144333", "Qwen2.5-VL-3B-Instruct"): "refuses: says there is nothing contradictory, no expansion",
    ("negation", "144333", "Qwen2.5-VL-7B-Instruct"): None,
    ("negation", "105014", "Qwen2.5-VL-3B-Instruct"): "refuses: says there is no contradiction to identify",
    ("traffic", "78", "Qwen2.5-VL-3B-Instruct"): "refuses: says it cannot answer without more detail",
    # heuristic false positives: a promise to answer, or "Answer:" used as a heading over an expansion
    ("knowledge", "validation_Art_15", "Qwen2-VL-2B-Instruct"): None,
    ("design", "9", "Qwen2.5-VL-3B-Instruct"): None,
    ("traffic", "38", "Qwen2.5-VL-3B-Instruct"): None,
}


def per_query_ndcg(path: Path) -> dict[str, float]:
    m = json.loads(path.read_text())
    return {q: v["ndcg_cut_10"] for q, v in m["per_query"].items()}


def flag_answer(text: str, options: list[str] | None) -> str | None:
    if ANSWER_RE.search(text):
        return "answers the question (answer-like phrasing)"
    for opt in options or []:
        opt = (opt or "").strip()
        if len(opt) >= 12 and opt.lower() in text.lower():
            return "answers the question (repeats an answer option verbatim)"
    return None


def clip(text: str) -> str:
    text = text.strip()
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS].rstrip() + f" [... {len(text) - MAX_CHARS} more characters]"


def quote(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines()) or ">"


def main() -> None:
    cfg = load_config()
    results = cfg["paths"]["results_dir"]
    data_dir = cfg["paths"]["data_dir"]
    captions = CaptionCache(cfg["paths"]["artifacts_dir"] / "captions" / CAPTIONER / "captions.jsonl").captions
    out = [
        "# Prompted-VLM rewrites: examples",
        "",
        f"Per subset: the query where rewriting helped nDCG@10 most and the one where it hurt most, by the mean change "
        f"over the three rewriters ({MODE} mode, {TAG}). Scores are nDCG@10 x100 for the original query and for each "
        f"rewrite. Rewrites longer than {MAX_CHARS} characters are clipped. A **flag** line marks rewrites that answer "
        "the question instead of expanding it, refuses, or degenerates (keyword heuristic, then every flag below "
        "was checked by eye; see REVIEWED in scripts/rewrite/02_examples.py).",
        "",
        "What the ten examples show:",
        "",
        "- **Answering is the common failure, and it cuts both ways.** All three rewriters answer the two Art "
        "questions and the slope-field question instead of expanding them. When the answer is right (7B names "
        "Hieronymus Bosch) the name alone retrieves the gold document; when it is a hallucinated name (three "
        "different wrong painters for the Manchester portrait) the rewrite has nothing left to match on and nDCG "
        "goes from 100 to 0. A retrieval reward will therefore reward correct answers, not reasoning per se.",
        "- **Refusals are a 3B habit.** On image-only negation queries and on the sparse traffic query the 3B says "
        "there is nothing to find, which leaves an empty query; the 7B lists candidate contradictory captions "
        "(the right kind of expansion) and the 2B restates the prompt.",
        "- **Design needs the original text.** The engineering queries carry exact dimensions and member names; "
        "every rewrite drops them for generic FSAE talk, which is why `replace` collapses design (61.9 to 21.9-58.8) "
        "and why `append` is the mode to use there.",
        "- **2B degenerates.** Its Energy rewrite repeats one sentence to the token cap (14 percent of its theorem "
        "rewrites hit the cap); it still retrieved the gold theorem because the first lines name the principle.",
        "",
    ]
    for subset in SUBSETS:
        _, queries, _ = load_subset(data_dir, subset)
        by_id = {str(q["id"]): q for q in queries}
        base = per_query_ndcg(results / CAPTIONER / subset / TAG / "metrics.json")
        scores = {rw: per_query_ndcg(results / "rewrites" / rw / f"eval-{MODE}" / subset / TAG / "metrics.json") for rw in REWRITERS}
        rewrites = {rw: load_rewrites(results / "rewrites" / rw / f"{subset}.jsonl") for rw in REWRITERS}
        deltas = {q: sum(scores[rw][q] - base[q] for rw in REWRITERS) / len(REWRITERS) for q in base
                  if all(q in scores[rw] for rw in REWRITERS)}
        helped = max(deltas, key=deltas.get)
        hurt = min(deltas, key=deltas.get)
        out.append(f"## {subset}")
        out.append("")
        for kind, qid in (("helped", helped), ("hurt", hurt)):
            q = by_id[qid]
            cat = q.get("category") or subset
            per = " / ".join(f"{rw.split('-VL-')[0]}-VL-{rw.split('-VL-')[1].split('-')[0]} {100 * scores[rw][qid]:.1f}" for rw in REWRITERS)
            out.append(f"### Rewrite {kind}: `{qid}` ({cat}), nDCG@10 original {100 * base[qid]:.1f} -> {per} "
                       f"(mean change {100 * deltas[qid]:+.1f})")
            out.append("")
            out.append(f"**Original query text:** {q.get('text') or '(image only)'}")
            out.append("")
            caps = [render_image(int(im['n']), captions.get(im['sha1']), cfg['text_assembly']['image_template']) for im in q.get("images", [])]
            out.append("**Query image caption(s):** " + (" ".join(caps) if caps else "(no image)"))
            out.append("")
            for rw in REWRITERS:
                text = rewrites[rw].get(qid, "")
                key = (subset, qid, rw)
                flag = REVIEWED[key] if key in REVIEWED else flag_answer(text, q.get("options"))
                out.append(f"**{rw} rewrite** ({100 * scores[rw][qid]:.1f}):" + (f" **flag: {flag}**" if flag else ""))
                out.append("")
                out.append(quote(clip(text)))
                out.append("")
    path = results / "rewrites" / "examples.md"
    path.write_text("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
