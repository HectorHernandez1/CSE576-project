#!/usr/bin/env python
"""Build the E-VQA training set (config `evqa_data`; why: review/suggestion.md). Three steps, each resumable:

    # 1. candidate pool + its images (CPU and network; ~3 GB from the iNaturalist zip, 2.8 GB landmarks tar stream)
    uv run python scripts/train/03_build_evqa.py pool --pool-train 300 --pool-dev 32     # smoke run
    scripts/launch.sh build_evqa uv run python scripts/train/03_build_evqa.py pool
    # 2. caption the pool (GPU; same captioner and cache as the MRMR index)
    scripts/launch.sh caption_evqa uv run python scripts/grpo/01_caption_train_images.py \
        --data-dir data/evqa --files pool_train.jsonl pool_dev.jsonl
    # 3. rank every candidate's gold section under the reward embedder, sample train/dev (GPU, minutes)
    uv run python scripts/train/03_build_evqa.py sample

Then train on it with `--set paths.train_data=data/evqa`. The reward embedder and its query instruction come from
configs/grpo.yaml, so the ranks are measured with exactly what the reward will score.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.common.mrmr_data import read_jsonl
from mmrqr.common.text_assembly import query_text
from mmrqr.train.evqa import (
    attach_images,
    fetch_images,
    gold_ranks,
    load_image_index,
    load_passages,
    load_questions,
    make_record,
    pick_pool,
    sample_by_rank,
    write_jsonl,
)
from mmrqr.train.grpo.run import load_captions

log = logging.getLogger("build_evqa")


def pool(cfg: dict, out_dir: Path, n_train: int, n_dev: int) -> None:
    for split, n in (("train", n_train), ("dev", n_dev)):
        t0 = time.time()
        rows = load_questions(cfg["m2kr_repo"], split)
        recs = [make_record(r, split) for r in pick_pool(rows, n, seed=cfg["seed"])]
        log.info("%s: %d questions -> pool of %d (one per image), %.0f s", split, len(rows), len(recs), time.time() - t0)
        s = fetch_images((r["images"][0]["img_path"] for r in recs), out_dir, cfg["images_repo"], cfg["archives"],
                         max_side=cfg["max_image_side"], workers=cfg["download_workers"])
        log.info("%s images: %d wanted, %d already here, %d fetched, %d failed", split, s.wanted, s.cached, s.fetched, s.failed)
        kept, missing = attach_images(recs, load_image_index(out_dir / "image_index.jsonl"))
        write_jsonl(out_dir / f"pool_{split}.jsonl", kept)
        print(f"pool_{split}.jsonl: {len(kept)} questions ({missing} dropped, image not fetched)")


def sample(cfg: dict, gcfg: dict, index_cfg: dict, out_dir: Path) -> None:
    from mmrqr.common.embedding import Qwen3Embedder

    captions = load_captions(index_cfg)
    template = index_cfg["text_assembly"]["image_template"]
    r = gcfg["reward"]
    embedder = Qwen3Embedder(r["embedder"], max_length=r["max_length"], batch_size=r["batch_size"], device=r.get("device"))
    summary: dict = {"embedder": r["embedder"], "instruction": r["instruction"]}
    for split in ("train", "dev"):
        recs = read_jsonl(out_dir / f"pool_{split}.jsonl")
        uncaptioned = [x["id"] for x in recs if x["images"][0]["sha1"] not in captions]
        if uncaptioned:
            raise SystemExit(f"{len(uncaptioned)} of {len(recs)} {split} pool images have no caption (e.g. {uncaptioned[0]}); "
                             f"run scripts/grpo/01_caption_train_images.py --data-dir {out_dir} --files pool_train.jsonl pool_dev.jsonl")
        ids, texts = load_passages(cfg["m2kr_repo"], split)
        row = {pid: i for i, pid in enumerate(ids)}
        gold = np.array([row[x["answer"]["id"]] for x in recs])
        t0 = time.time()
        passages = embedder.encode_docs(texts)
        queries = embedder.encode_queries([query_text(x, captions, template) for x in recs], r["instruction"], show_progress=True)
        ranks = gold_ranks(queries, passages, gold)
        log.info("%s: %d queries ranked against %d passages, %.0f s", split, len(recs), len(ids), time.time() - t0)
        by_id = {x["id"]: int(k) for x, k in zip(recs, ranks)}
        write_jsonl(out_dir / f"ranks_{split}.jsonl", ({"id": i, "rank": k} for i, k in by_id.items()))
        stats = {"pool": len(recs), "passages": len(ids), "median_rank": float(np.median(ranks)),
                 "recall@5": float((ranks <= 5).mean()), "recall@10": float((ranks <= 10).mean()),
                 "recall@200": float((ranks <= 200).mean())}
        if split == "train":
            chosen, counts = sample_by_rank(recs, by_id, cfg["bins"], seed=cfg["seed"])
            stats["bins"] = [c.__dict__ for c in counts]
            print(f"\ntrain pool {len(recs)}: median gold rank {stats['median_rank']:.0f}, R@10 {stats['recall@10']:.3f}, "
                  f"R@200 {stats['recall@200']:.3f}")
            print(f"{'ranks':>10s} {'wanted':>7s} {'available':>9s} {'taken':>6s}")
            for c in counts:
                print(f"{c.lo:>4d}-{str(c.hi or ''):<5s} {c.wanted:7d} {c.available:9d} {c.taken:6d}")
        else:
            chosen = random.Random(cfg["seed"]).sample(sorted(recs, key=lambda x: x["id"]), min(cfg["dev_size"], len(recs)))
            chosen.sort(key=lambda x: x["id"])
            print(f"dev pool {len(recs)}: median gold rank {stats['median_rank']:.0f}, R@10 {stats['recall@10']:.3f}")
        for x in chosen:
            x["gold_rank"] = by_id[x["id"]]
        stats["written"] = write_jsonl(out_dir / f"{split}.jsonl", chosen)
        summary[split] = stats
        print(f"{split}.jsonl: {stats['written']} questions")
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"written under {out_dir}; summary in build_summary.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pool", "sample"])
    p.add_argument("--config", default=None, help="index config (default: configs/index.yaml)")
    p.add_argument("--grpo-config", default=str(REPO_ROOT / "configs" / "grpo.yaml"))
    p.add_argument("--out-dir", default=None, help="default: config evqa_data.out_dir")
    p.add_argument("--pool-train", type=int, default=None, help="train candidates (default: config pool_train)")
    p.add_argument("--pool-dev", type=int, default=None, help="dev candidates (default: config pool_dev)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    index_cfg = load_config(args.config)
    cfg = index_cfg["evqa_data"]
    out_dir = Path(args.out_dir or cfg["out_dir"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    if args.step == "pool":
        pool(cfg, out_dir, args.pool_train or cfg["pool_train"], args.pool_dev or cfg["pool_dev"])
    else:
        sample(cfg, load_config(args.grpo_config), index_cfg, out_dir)


if __name__ == "__main__":
    main()
