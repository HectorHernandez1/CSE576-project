#!/usr/bin/env python
"""Train one VGPO run using the repository's TRL backend and shared MM-RQR reward."""

from __future__ import annotations

import argparse
import logging
import re

import yaml

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.train.grpo.reward import EmbeddingReward
from mmrqr.train.grpo.run import (
    build_lora, load_training_examples, make_embedder, patch_vllm_engine, resume_from,
    run_dir_for, smoke_overrides, targets_cache_path, vllm_engine_kwargs,
)
from mmrqr.train.grpo.data import to_dataset
from mmrqr.train.grpo.run import load_processor
from mmrqr.train.vgpo.trl_run import train_trl_vgpo


def parse_value(raw: str):
    if raw.strip().lower() in {"yes", "no", "on", "off"}:
        return raw.strip()
    value = yaml.safe_load(raw)
    if isinstance(value, str) and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)", value.strip()):
        return float(value)
    return raw if isinstance(value, (dict, list)) else value


def apply_overrides(cfg: dict, items: list[str]) -> None:
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise SystemExit(f"unknown config key {key!r}")
            node = node[part]
        if parts[-1] not in node:
            raise SystemExit(f"unknown config key {key!r}")
        node[parts[-1]] = parse_value(raw)
        cfg.setdefault("_set_keys", {}).setdefault(parts[0], []).append(parts[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "vgpo_trl.yaml"))
    parser.add_argument("--index-config", default=str(REPO_ROOT / "configs" / "index.yaml"))
    parser.add_argument("--run-name")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    elif args.smoke:
        cfg["run_name"] += "_smoke"
    apply_overrides(cfg, args.set)
    index_cfg = load_config(args.index_config)
    logging.info("TRL VGPO run %s -> %s", cfg["run_name"], run_dir_for(cfg))
    helpers = {
        "EmbeddingReward": EmbeddingReward, "build_lora": build_lora,
        "load_processor": load_processor, "load_training_examples": load_training_examples,
        "make_embedder": make_embedder, "patch_vllm_engine": patch_vllm_engine,
        "resume_from": resume_from, "run_dir_for": run_dir_for,
        "smoke_overrides": smoke_overrides, "targets_cache_path": targets_cache_path,
        "to_dataset": to_dataset, "vllm_engine_kwargs": vllm_engine_kwargs,
    }
    merged = train_trl_vgpo(cfg, index_cfg, helpers, smoke=args.smoke, resume=args.resume)
    print(f"\nmerged policy: {merged}\nnext: bash scripts/vgpo_trl/03_eval_policy.sh {cfg['run_name']}")


if __name__ == "__main__":
    main()
