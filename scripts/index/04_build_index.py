#!/usr/bin/env python
"""Step 4: build the FAISS exact inner-product index from saved embeddings, and a BM25 index over the same text.

    uv run python scripts/index/04_build_index.py
    uv run python scripts/index/04_build_index.py --embedder Qwen/Qwen3-Embedding-4B --no-bm25
"""

from __future__ import annotations

import json
import logging

import numpy as np

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import doc_text
from mmrqr.index.captioning import CaptionCache
from mmrqr.index.indexing import build_bm25, build_flat_index, save_bm25, save_dense

log = logging.getLogger("index")


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--embedder", default=None)
    p.add_argument("--captioner", default=None)
    p.add_argument("--no-dense", action="store_true")
    p.add_argument("--no-bm25", action="store_true")
    args = p.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    embedder_name = args.embedder or cfg["embedding"]["model"]
    captioner_name = args.captioner or cfg["captioning"]["model"]
    layout = ArtifactLayout(artifacts_dir, captioner_name, embedder_name)
    bm25_cfg = cfg["index"]["bm25"]
    template = cfg["text_assembly"]["image_template"]

    cache = CaptionCache(layout.captions_file) if not args.no_bm25 else None
    for subset in subsets:
        if not args.no_dense:
            emb_dir = layout.embeddings_dir(subset)
            emb = np.load(emb_dir / "doc_emb.npy")
            doc_ids = json.loads((emb_dir / "doc_ids.json").read_text())
            assert len(doc_ids) == emb.shape[0]
            save_dense(layout.dense_index_dir(subset), build_flat_index(emb), doc_ids)
        if not args.no_bm25:
            corpus, _, _ = load_subset(data_dir, subset)
            if args.limit:
                corpus = corpus[: args.limit]
            texts = [doc_text(rec, cache.captions, template) for rec in corpus]
            retriever = build_bm25(texts, k1=bm25_cfg["k1"], b=bm25_cfg["b"], stemmer_lang=bm25_cfg["stemmer"])
            save_bm25(layout.bm25_index_dir(subset), retriever, [rec["id"] for rec in corpus], bm25_cfg["stemmer"])
        log.info("%s: index built", subset)


if __name__ == "__main__":
    main()
