#!/usr/bin/env python
"""Precompute a run's reward targets (answer embeddings and base cosines) into a shared cache, so a big reward
embedder's targets are embedded once and every run that names the same `reward.targets_cache` loads them.

    uv run python scripts/grpo/00_reward_targets.py --config configs/grpo_sol.yaml \
        --set reward.embedder=Qwen/Qwen3-Embedding-8B data.train_sample=8000 \
              reward.targets_cache=artifacts/reward_targets/Qwen3-Embedding-8B.npz

Same examples as the training run (same config, same `data.*` settings), so the cache is complete for it; a run
whose examples are missing from the cache embeds the rest itself at start-up. Needs the training set and captions.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mmrqr.common.config import REPO_ROOT, load_config  # noqa: E402

log = logging.getLogger("reward_targets")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "grpo.yaml"))
    p.add_argument("--index-config", default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    train_script = __import__("importlib").import_module("02_train")       # the same --set parsing as the trainer
    cfg = load_config(args.config)
    train_script.apply_overrides(cfg, args.set)
    index_cfg = load_config(args.index_config)
    r = cfg["reward"]
    if not r.get("targets_cache"):
        raise SystemExit("set reward.targets_cache=<path> (the run must name the same path to use these targets)")

    from mmrqr.common.embedding import Qwen3Embedder
    from mmrqr.train.grpo.reward import EmbeddingReward
    from mmrqr.train.grpo.run import (data_sources, load_training_examples, make_embedder, reward_targets_tag,
                                      run_dir_for, targets_cache_path, train_data_dir)

    if data_sources(cfg):
        raise SystemExit("a mixed run (data.sources) keeps one targets cache per source under the run and embeds them "
                         "at start-up; this script fills a single shared cache")
    train_ex, dev_ex = load_training_examples(cfg, index_cfg, train_data_dir(cfg), smoke=False)
    reward = EmbeddingReward(make_embedder(r, Qwen3Embedder), r["instruction"], r["score"], r["empty_completion_reward"])
    cache = targets_cache_path(r, run_dir_for(cfg))
    t0 = time.time()
    n = reward.precompute(train_ex + dev_ex, cache=cache, tag=reward_targets_tag(cfg))
    log.info("%s: %d targets (%d computed now, %.0f s); mean base cos %.3f", cache, len(reward.base_cos), n,
             time.time() - t0, sum(reward.base_cos.values()) / len(reward.base_cos))


if __name__ == "__main__":
    main()
