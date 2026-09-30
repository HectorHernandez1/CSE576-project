#!/usr/bin/env python
"""Step 3: assemble captioned document text and embed it with the frozen text embedder.

    uv run python scripts/index/03_embed_corpus.py                                  # Qwen3-Embedding-0.6B
    uv run python scripts/index/03_embed_corpus.py --embedder Qwen/Qwen3-Embedding-4B
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout
from mmrqr.common.embedding import Qwen3Embedder
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import doc_text
from mmrqr.index.captioning import CaptionCache

log = logging.getLogger("embed")


def encode_in_chunks(embedder: Qwen3Embedder, texts: list[str], parts_dir, chunk_size: int) -> np.ndarray:
    """Encode `texts` in chunks saved as parts/part_XXXX.npy; a rerun resumes at the first missing chunk."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    n_chunks = (len(texts) + chunk_size - 1) // chunk_size
    for i in range(n_chunks):
        part = parts_dir / f"part_{i:04d}.npy"
        if part.exists():
            chunks.append(np.load(part))
            continue
        emb = embedder.encode_docs(texts[i * chunk_size : (i + 1) * chunk_size], show_progress=n_chunks == 1)
        np.save(part.with_suffix(".tmp.npy"), emb)
        part.with_suffix(".tmp.npy").replace(part)
        chunks.append(emb)
        log.info("chunk %d/%d done (%d docs)", i + 1, n_chunks, min((i + 1) * chunk_size, len(texts)))
    return np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--embedder", default=None, help="default: config embedding.model")
    p.add_argument("--captioner", default=None, help="default: config captioning.model")
    p.add_argument("--batch-size", type=int, default=None, help="default: config embedding.batch_size (use 8 for 4B)")
    p.add_argument("--force", action="store_true", help="re-embed even if outputs exist")
    p.add_argument("--chunk-size", type=int, default=2048, help="docs per checkpointed chunk (resume after a crash)")
    args = p.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    emb_cfg = cfg["embedding"]
    embedder_name = args.embedder or emb_cfg["model"]
    captioner_name = args.captioner or cfg["captioning"]["model"]
    layout = ArtifactLayout(artifacts_dir, captioner_name, embedder_name)
    template = cfg["text_assembly"]["image_template"]

    cache = CaptionCache(layout.captions_file)
    embedder = None
    for subset in subsets:
        out_dir = layout.embeddings_dir(subset)
        if (out_dir / "doc_emb.npy").exists() and not args.force and not args.limit:
            log.info("%s: embeddings exist at %s, skipping (use --force)", subset, out_dir)
            continue
        corpus, _, _ = load_subset(data_dir, subset)
        if args.limit:
            corpus = corpus[: args.limit]
        texts = [doc_text(rec, cache.captions, template) for rec in corpus]
        missing = sum(1 for rec in corpus for img in rec["images"] if img["sha1"] not in cache)
        if missing:
            log.warning("%s: %d document images have no caption yet (rendered as [Image N])", subset, missing)
        if embedder is None:
            embedder = Qwen3Embedder(
                embedder_name,
                max_length=emb_cfg["max_length"],
                dtype=emb_cfg["dtype"],
                batch_size=args.batch_size or emb_cfg["batch_size"],
            )
        t0 = time.time()
        emb = encode_in_chunks(embedder, texts, out_dir / "parts", args.chunk_size)
        dt = time.time() - t0
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "doc_emb.npy", emb)
        for part in (out_dir / "parts").glob("part_*.npy"):
            part.unlink()
        (out_dir / "doc_ids.json").write_text(json.dumps([rec["id"] for rec in corpus]))
        meta = {
            "embedder": embedder_name,
            "captioner": captioner_name,
            "max_length": emb_cfg["max_length"],
            "n_docs": len(corpus),
            "dim": int(emb.shape[1]),
            "missing_captions": missing,
            "seconds": round(dt, 1),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        log.info("%s: embedded %d docs (dim %d) in %.0fs -> %s", subset, len(corpus), emb.shape[1], dt, out_dir)


if __name__ == "__main__":
    main()
