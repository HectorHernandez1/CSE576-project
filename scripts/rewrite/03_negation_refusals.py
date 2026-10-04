#!/usr/bin/env python
"""Why prompted rewriting hurts negation: per rewriter, how many rewrites refuse ("there is nothing
contradictory"), how long they are, and how many of the gold document's object names survive in the query,
next to nDCG@10 for replace and append. Negation queries are image-only, so the no-rewrite query is the image
caption; documents are "This image includes A, B, C but no D." and the gold one names an object that is present.
Refusals are counted by a keyword heuristic (see REFUSAL_RE). Prints a markdown table.

    uv run python scripts/rewrite/03_negation_refusals.py
    uv run python scripts/rewrite/03_negation_refusals.py --tag dense-Qwen3-Embedding-8B
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from mmrqr.common.config import load_config
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import query_text
from mmrqr.index.captioning import CaptionCache
from mmrqr.rewrite.rewrites import load_rewrites

SUBSET = "negation"
REWRITERS = ["Qwen2-VL-2B-Instruct", "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B-Instruct"]
CAPTIONER = "Qwen2-VL-2B-Instruct"
REFUSAL_RE = re.compile(
    r"(?i)(there (is|are) no|does not (contain|have|provide|show) any|no) contradict\w*( information| descriptions?)?"
)
DOC_RE = re.compile(r"This image includes (.*) but no (.*)\.")


def per_query_ndcg(path: Path) -> dict[str, float]:
    m = json.loads(path.read_text())
    return {q: v["ndcg_cut_10"] for q, v in m["per_query"].items()}


def gold_objects(doc: str) -> list[str]:
    m = DOC_RE.match(doc.strip())
    return [o.strip() for o in m.group(1).split(",")] + [m.group(2).strip()] if m else []


def object_coverage(texts: dict[str, str], objects: dict[str, list[str]]) -> float:
    found = total = 0
    for qid, objs in objects.items():
        text = texts.get(qid, "").lower()
        total += len(objs)
        found += sum(o.lower() in text for o in objs)
    return 100 * found / total


def row(name: str, texts: dict[str, str], objects: dict[str, list[str]], scores: list[dict[str, float] | None]) -> str:
    n = len(objects)
    words = sum(len(texts.get(q, "").split()) for q in objects) / n
    refusals = sum(bool(REFUSAL_RE.search(texts.get(q, ""))) for q in objects)
    cells = [name, f"{refusals} / {n}", f"{words:.0f}", f"{object_coverage(texts, objects):.0f}%"]
    for s in scores:
        cells.append("" if s is None else f"{100 * sum(s.values()) / len(s):.1f}")
    replace = scores[0]
    cells.append(str(sum(v > 0 for v in replace.values())))
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dense-Qwen3-Embedding-4B", help="retriever run directory name")
    args = ap.parse_args()
    cfg = load_config()
    results = cfg["paths"]["results_dir"]
    captions = CaptionCache(cfg["paths"]["artifacts_dir"] / "captions" / CAPTIONER / "captions.jsonl").captions
    corpus, queries, qrels_path = load_subset(cfg["paths"]["data_dir"], SUBSET)
    docs = {str(d["id"]): d["text"] for d in corpus}
    with open(qrels_path) as f:
        gold = {r["query-id"]: r["corpus-id"] for r in csv.DictReader(f, delimiter="\t") if int(r["score"]) > 0}
    objects = {q: gold_objects(docs[d]) for q, d in gold.items()}
    original = {str(q["id"]): query_text(q, captions, cfg["text_assembly"]["image_template"]) for q in queries}

    print(f"negation, {args.tag}; nDCG@10 x100; 'gold in top 10' is for the replace column")
    print()
    print("| query | refusals | mean words | gold object names in query | nDCG@10 replace | nDCG@10 append | gold in top 10 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    base = per_query_ndcg(results / CAPTIONER / SUBSET / args.tag / "metrics.json")
    print(row("original query (caption)", original, objects, [base, None]))
    for rw in REWRITERS:
        root = results / "rewrites" / rw
        scores = [per_query_ndcg(root / f"eval-{mode}" / SUBSET / args.tag / "metrics.json") for mode in ("replace", "append")]
        print(row(rw.removesuffix("-Instruct"), load_rewrites(root / f"{SUBSET}.jsonl"), objects, scores))


if __name__ == "__main__":
    main()
