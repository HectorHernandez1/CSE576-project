#!/usr/bin/env python
"""GRPO step 1: caption the training-set images so the reward's "original query" (text + captions) exists.

Same captioner, prompt and cache as the MRMR index (artifacts/captions/<captioner>/captions.jsonl, keyed by
image sha1), so nothing is captioned twice and the training queries read exactly like the MRMR queries.

    uv run python scripts/grpo/01_caption_train_images.py --limit 50     # smoke run
    nohup uv run python scripts/grpo/01_caption_train_images.py > logs/caption_train.log 2>&1 &
    uv run python scripts/grpo/01_caption_train_images.py --data-dir data/evqa --files pool_train.jsonl pool_dev.jsonl
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, ArtifactLayout, load_config
from mmrqr.common.mrmr_data import read_jsonl
from mmrqr.index.captioning import CaptionCache, VLLMCaptioner

log = logging.getLogger("caption_train")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="index config (default: configs/index.yaml)")
    p.add_argument("--grpo-config", default=str(REPO_ROOT / "configs" / "grpo.yaml"))
    p.add_argument("--data-dir", default=None, help="default: grpo config paths.train_data")
    p.add_argument("--files", nargs="+", default=["train.jsonl", "dev.jsonl"], help="record files under --data-dir")
    p.add_argument("--limit", type=int, default=None, help="images to caption (smoke runs)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    gcfg = load_config(args.grpo_config)
    data_dir = Path(args.data_dir or gcfg["paths"]["train_data"])
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    cap = cfg["captioning"]
    layout = ArtifactLayout(cfg["paths"]["artifacts_dir"], cap["model"])

    items: dict[str, Path] = {}
    for name in args.files:
        f = data_dir / name
        if not f.exists():
            raise SystemExit(f"{f} missing; build the training set first (scripts/train/01_build_stackexchange.py or 03_build_evqa.py)")
        for rec in read_jsonl(f):
            for img in rec["images"]:
                items.setdefault(img["sha1"], data_dir / img["path"])
    cache = CaptionCache(layout.captions_file)
    todo = [(s, p) for s, p in items.items() if s not in cache]
    if args.limit:
        todo = todo[: args.limit]
    log.info("%d unique training images, %d to caption", len(items), len(todo))
    if not todo:
        return
    captioner = VLLMCaptioner(model=cap["model"], prompt=cap["prompt"], max_new_tokens=cap["max_new_tokens"],
                              temperature=cap["temperature"], gpu_memory_utilization=cap["gpu_memory_utilization"],
                              max_model_len=cap["max_model_len"], max_pixels=cap.get("max_pixels"))
    n = captioner.caption_paths(todo, cache, batch_size=args.batch_size)
    log.info("captioned %d images -> %s (cache now %d)", n, layout.captions_file, len(cache.captions))


if __name__ == "__main__":
    main()
