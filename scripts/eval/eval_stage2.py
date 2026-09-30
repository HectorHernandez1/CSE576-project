#!/usr/bin/env python
"""Stage-2-only evaluation: original query (text + query-image captions) -> index -> nDCG@10 / Recall@100.

This is experiment row 1 ("2 only: captions + embedding"); MRMR reports 54.1 nDCG@10 overall for
Qwen3-Embedding-8B with Qwen2-VL-2B captions. Any stage-1 rewriter later plugs in by replacing the query text.

    uv run python scripts/eval/eval_stage2.py                      # dense + bm25, default models
    uv run python scripts/eval/eval_stage2.py --retriever dense --embedder Qwen/Qwen3-Embedding-4B
    uv run python scripts/eval/eval_stage2.py --subset theorem --show 3   # print top-3 vs gold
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

    cache = CaptionCache(layout.captions_file)
    retrievers = ["dense", "bm25"] if args.retriever == "both" else [args.retriever]
    embedder = Qwen3Embedder(embedder_name, max_length=cfg["embedding"]["max_length"],
                             dtype=cfg["embedding"]["dtype"], batch_size=args.batch_size or cfg["embedding"]["batch_size"]) \
        if "dense" in retrievers else None

    summary: dict[str, dict[str, dict]] = {}
    for subset in subsets:
        corpus, queries, qrels_path = load_subset(data_dir, subset)
        if args.limit:
            queries = queries[: args.limit]
        qrels = load_qrels(qrels_path)
        qids = [q["id"] for q in queries]
        texts = [query_text(q, cache.captions, template) for q in queries]
        categories = {q["id"]: q.get("category") or subset for q in queries}
        missing = sum(1 for q in queries for img in q["images"] if img["sha1"] not in cache)
        if missing:
            log.warning("%s: %d query images have no caption", subset, missing)

        for name in retrievers:
            if name == "dense":
                vecs = embedder.encode_queries(texts, cfg["embedding"]["query_instructions"][subset])
                run = DenseRetriever(layout.dense_index_dir(subset)).search(qids, vecs, k)
                tag = f"dense-{layout.embedder}"
            else:
                run = BM25Retriever(layout.bm25_index_dir(subset)).search(qids, texts, k)
                tag = "bm25"
            per_query = evaluate(run, {q: d for q, d in qrels.items() if q in set(qids)}, metrics)
            by_cat = mean_by_category(per_query, categories)
            out = results_dir / layout.captioner / subset / tag
            out.mkdir(parents=True, exist_ok=True)
            write_run(run, out / "run.trec", tag)
            save_json({"subset": subset, "retriever": tag, "k": k, "by_category": by_cat, "per_query": per_query},
                      out / "metrics.json")
            print_table(f"{subset} / {tag}", by_cat, metrics)
            summary.setdefault(tag, {})[subset] = by_cat["all"]

            for q in queries[: args.show]:
                gold = sorted(qrels.get(q["id"], {}))
                top = [d for d, _ in sorted(run[q["id"]].items(), key=lambda x: -x[1])[:3]]
                hit = "HIT" if set(top) & set(gold) else "miss"
                print(f"  [{hit}] {q['id']}: top3={top} gold={gold}\n        q: {texts[qids.index(q['id'])][:160]!r}")

    print("\n== summary (nDCG@10 / Recall@100, x100)")
    print(f"{'retriever':28s} " + " ".join(f"{s:>16s}" for s in subsets))
    for tag, per_subset in summary.items():
        cells = [f"{100 * per_subset[s]['ndcg_cut_10']:6.1f}/{100 * per_subset[s]['recall_100']:6.1f}" if s in per_subset else "" for s in subsets]
        print(f"{tag:28s} " + " ".join(f"{c:>16s}" for c in cells))
    save_json(summary, results_dir / layout.captioner / "summary.json")


if __name__ == "__main__":
    main()
