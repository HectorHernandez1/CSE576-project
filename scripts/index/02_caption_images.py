#!/usr/bin/env python
"""Step 2: caption every corpus and query image with a small VLM through vLLM (offline, cached by hash).

    uv run python scripts/index/02_caption_images.py                     # default captioner from config
    uv run python scripts/index/02_caption_images.py --limit 50          # smoke run
    uv run python scripts/index/02_caption_images.py --model Qwen/Qwen2.5-VL-7B-Instruct
"""

from __future__ import annotations

import logging
from pathlib import Path

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout
from mmrqr.common.mrmr_data import all_images, load_subset
from mmrqr.index.captioning import CaptionCache, VLLMCaptioner

log = logging.getLogger("caption")


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--model", default=None, help="captioner model (default: config captioning.model)")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    cap = cfg["captioning"]
    model = args.model or cap["model"]
    layout = ArtifactLayout(artifacts_dir, model)

    items: dict[str, Path] = {}
    for subset in subsets:
        corpus, queries, _ = load_subset(data_dir, subset)
        if args.limit:
            corpus, queries = corpus[: args.limit], queries[: args.limit]
        n_before = len(items)
        for rec_set in (corpus, queries):
            for sha1, path in all_images(rec_set, data_dir, subset).items():
                items.setdefault(sha1, path)
        log.info("%s: %d new unique images (total %d)", subset, len(items) - n_before, len(items))

    cache = CaptionCache(layout.captions_file)
    todo = [(s, p) for s, p in items.items() if s not in cache]
    if not todo:
        log.info("nothing to caption; cache has all %d images", len(items))
        return

    captioner = VLLMCaptioner(
        model=model,
        prompt=cap["prompt"],
        max_new_tokens=cap["max_new_tokens"],
        temperature=cap["temperature"],
        gpu_memory_utilization=cap["gpu_memory_utilization"],
        max_model_len=cap["max_model_len"],
        max_pixels=cap.get("max_pixels"),
    )
    n = captioner.caption_paths(todo, cache, batch_size=args.batch_size)
    log.info("captioned %d images -> %s (cache now %d)", n, layout.captions_file, len(cache.captions))


if __name__ == "__main__":
    main()
