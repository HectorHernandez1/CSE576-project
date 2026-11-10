#!/usr/bin/env python
"""Stage-2-only evaluation: original query (text + query-image captions) -> index -> nDCG@10 / Recall@100.

This is experiment row 1 ("2 only: captions + embedding"); MRMR reports 54.1 nDCG@10 overall for
Qwen3-Embedding-8B with Qwen2-VL-2B captions. Any stage-1 rewriter later plugs in by replacing the query text.

    uv run python scripts/eval/eval_stage2.py                      # dense + bm25, default models
    uv run python scripts/eval/eval_stage2.py --retriever dense --embedder Qwen/Qwen3-Embedding-4B
    uv run python scripts/eval/eval_stage2.py --subset theorem --show 3   # print top-3 vs gold

With a stage-1 rewriter's output (results/rewrites/<model>/<subset>.jsonl from scripts/rewrite/), the rewrite
either replaces the original query or is appended to it; results then go under <rewrites>/eval-<mode>/:

    uv run python scripts/eval/eval_stage2.py --rewrites results/rewrites/Qwen2-VL-2B-Instruct \
        --rewrite-mode replace --embedder Qwen/Qwen3-Embedding-4B --batch-size 8
"""

from __future__ import annotations

import logging
from pathlib import Path

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout, REPO_ROOT
from mmrqr.common.embedding import Qwen3Embedder
from mmrqr.common.evaluation import evaluate, load_qrels, mean_by_category, save_json, write_run
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import query_text
from mmrqr.index.captioning import CaptionCache
from mmrqr.index.retrieval import BM25Retriever, DenseRetriever
from mmrqr.common.answer_tags import PARTS
from mmrqr.rewrite.rewrites import MODES, apply_rewrite, load_rewrites

log = logging.getLogger("eval")


def print_table(title: str, by_cat: dict[str, dict[str, float]], metrics: list[str]) -> None:
    print(f"\n== {title}")
    print(f"{'category':22s} {'n':>5s} " + " ".join(f"{m:>12s}" for m in metrics))
    cats = ["all"] + sorted(c for c in by_cat if c != "all")
    for c in cats:
        row = by_cat[c]
        print(f"{c:22s} {row['n_queries']:5d} " + " ".join(f"{100 * row[m]:12.1f}" for m in metrics))


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--embedder", default=None)
    p.add_argument("--captioner", default=None)
    p.add_argument("--batch-size", type=int, default=None, help="default: config embedding.batch_size (use 8 for 4B)")
    p.add_argument("--retriever", choices=["dense", "bm25", "both"], default="both")
    p.add_argument("--k", type=int, default=None, help="candidates per query (default: config evaluation.top_k)")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--show", type=int, default=0, help="print top-3 vs gold for the first N queries per subset")
    p.add_argument("--rewrites", default=None, help="directory with <subset>.jsonl rewritten queries (stage-1 output)")
    p.add_argument("--rewrite-mode", nargs="+", choices=MODES, default=["replace"],
                   help="how a rewrite is used as the query: replace it or append it to the original")
    p.add_argument("--rewrite-part", choices=PARTS, default="whole",
                   help="answer: only the <answer> … </answer> text of each rewrite is the query (the think_answer prompt; "
                        "a rewrite without the tags falls back to the original query)")
    args = p.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    embedder_name = args.embedder or cfg["embedding"]["model"]
    captioner_name = args.captioner or cfg["captioning"]["model"]
    layout = ArtifactLayout(artifacts_dir, captioner_name, embedder_name)
    metrics = cfg["evaluation"]["metrics"]
    k = args.k or cfg["evaluation"]["top_k"]
    template = cfg["text_assembly"]["image_template"]
    results_dir = Path(args.results_dir) if args.results_dir else cfg["paths"]["results_dir"]
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    rewrites_dir = Path(args.rewrites) if args.rewrites else None
    if rewrites_dir and not rewrites_dir.is_absolute():
        rewrites_dir = REPO_ROOT / rewrites_dir
    # (mode, output root): the plain stage-2 run has one "mode" (original query) under results/<captioner>/
    variants = [(m, rewrites_dir / f"eval-{m}") for m in args.rewrite_mode] if rewrites_dir \
        else [(None, results_dir / layout.captioner)]

    cache = CaptionCache(layout.captions_file)
    retrievers = ["dense", "bm25"] if args.retriever == "both" else [args.retriever]
    embedder = Qwen3Embedder(embedder_name, max_length=cfg["embedding"]["max_length"],
                             dtype=cfg["embedding"]["dtype"], batch_size=args.batch_size or cfg["embedding"]["batch_size"]) \
        if "dense" in retrievers else None

    summaries: dict[str, dict[str, dict[str, dict]]] = {str(root): {} for _, root in variants}
    for subset in subsets:
        corpus, queries, qrels_path = load_subset(data_dir, subset)
        if args.limit:
            queries = queries[: args.limit]
        qrels = load_qrels(qrels_path)
        qids = [q["id"] for q in queries]
        originals = [query_text(q, cache.captions, template) for q in queries]
        categories = {q["id"]: q.get("category") or subset for q in queries}
        missing = sum(1 for q in queries for img in q["images"] if img["sha1"] not in cache)
        if missing:
            log.warning("%s: %d query images have no caption", subset, missing)
        rewrites = load_rewrites(rewrites_dir / f"{subset}.jsonl", args.rewrite_part) if rewrites_dir else {}
        if rewrites_dir:
            absent = [q for q in qids if not rewrites.get(q, "").strip()]
            if absent:
                log.warning("%s: %d/%d queries have no rewrite; using the original query for them", subset, len(absent), len(qids))

        for (mode, out_root), name in ((v, r) for v in variants for r in retrievers):
            texts = originals if mode is None else [apply_rewrite(o, rewrites.get(q), mode) for o, q in zip(originals, qids)]
            summary = summaries[str(out_root)]
            if name == "dense":
                vecs = embedder.encode_queries(texts, cfg["embedding"]["query_instructions"][subset])
                run = DenseRetriever(layout.dense_index_dir(subset)).search(qids, vecs, k)
                tag = f"dense-{layout.embedder}"
            else:
                run = BM25Retriever(layout.bm25_index_dir(subset)).search(qids, texts, k)
                tag = "bm25"
            per_query = evaluate(run, {q: d for q, d in qrels.items() if q in set(qids)}, metrics)
            by_cat = mean_by_category(per_query, categories)
            out = out_root / subset / tag
            out.mkdir(parents=True, exist_ok=True)
            write_run(run, out / "run.trec", tag)
            save_json({"subset": subset, "retriever": tag, "k": k, "rewrite_mode": mode,
                       "rewrites": str(rewrites_dir) if rewrites_dir else None,
                       "rewrite_part": args.rewrite_part if rewrites_dir else None,
                       "by_category": by_cat, "per_query": per_query}, out / "metrics.json")
            print_table(f"{subset} / {tag}" if mode is None else f"{subset} / {mode} / {tag}", by_cat, metrics)
            summary.setdefault(tag, {})[subset] = by_cat["all"]

            for q in queries[: args.show]:
                gold = sorted(qrels.get(q["id"], {}))
                top = [d for d, _ in sorted(run[q["id"]].items(), key=lambda x: -x[1])[:3]]
                hit = "HIT" if set(top) & set(gold) else "miss"
                print(f"  [{hit}] {q['id']}: top3={top} gold={gold}\n        q: {texts[qids.index(q['id'])][:160]!r}")

    for (mode, out_root) in variants:
        summary = summaries[str(out_root)]
        print(f"\n== summary (nDCG@10 / Recall@100, x100)" + (f", rewrite mode = {mode}" if mode else ""))
        print(f"{'retriever':28s} " + " ".join(f"{s:>16s}" for s in subsets))
        for tag, per_subset in summary.items():
            cells = [f"{100 * per_subset[s]['ndcg_cut_10']:6.1f}/{100 * per_subset[s]['recall_100']:6.1f}" if s in per_subset else "" for s in subsets]
            print(f"{tag:28s} " + " ".join(f"{c:>16s}" for c in cells))
        save_json(summary, out_root / "summary.json")


if __name__ == "__main__":
    main()
