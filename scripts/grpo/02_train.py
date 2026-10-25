#!/usr/bin/env python
"""GRPO step 2: train the stage-1 rewriter (configs/grpo.yaml) and write the merged policy under runs/grpo/<run>/.

    uv run python scripts/grpo/02_train.py --smoke                      # 3 tiny steps end to end (~5 min)
    nohup uv run python scripts/grpo/02_train.py > runs/grpo/3b_first/train.log 2>&1 &
    uv run python scripts/grpo/02_train.py --resume                     # continue from the last checkpoint
    uv run python scripts/grpo/02_train.py --run-name 3b_append --set reward.score=append grpo.max_steps=600

Needs the train extra installed (`uv sync --extra train`) and the training set built and captioned.
"""

from __future__ import annotations

import argparse
import logging

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.train.grpo.run import run_dir_for, train

log = logging.getLogger("grpo")


def parse_override_value(raw: str):
    """A `--set` value as a YAML scalar (600 -> int, null -> None, true -> bool), with one repair: PyYAML reads
    exponents without a dot, `5e-6` or `1e-6`, as *strings*, and a string learning rate crashes the optimizer at
    step 1 (run 8 on Sol, Oct 25, 2026: `--set grpo.learning_rate=5e-6`). Such strings become floats here."""
    import re

    import yaml

    value = yaml.safe_load(raw)
    if isinstance(value, str) and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)", value.strip()):
        return float(value)
    return value


def apply_overrides(cfg: dict, items: list[str]) -> None:
    """`a.b.c=value` overrides; values are parsed with parse_override_value (600 an int, 1e-6 a float, null None)."""
    for item in items:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise SystemExit(f"unknown config key {key!r}")
        node[parts[-1]] = parse_override_value(raw)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "grpo.yaml"))
    p.add_argument("--index-config", default=None, help="default: configs/index.yaml")
    p.add_argument("--run-name", default=None, help="override run_name (outputs under runs/grpo/<run-name>)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any config key, e.g. grpo.max_steps=600")
    p.add_argument("--smoke", action="store_true", help="3 tiny steps on 64 examples to prove the loop runs")
    p.add_argument("--resume", action="store_true", help="resume from the last checkpoint of this run")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.smoke and not args.run_name:
        cfg["run_name"] = cfg["run_name"] + "_smoke"
    apply_overrides(cfg, args.set)
    index_cfg = load_config(args.index_config)
    log.info("run %s -> %s", cfg["run_name"], run_dir_for(cfg))
    merged = train(cfg, index_cfg, smoke=args.smoke, resume=args.resume)
    print(f"\nmerged policy: {merged}\nnext: scripts/grpo/03_eval_policy.sh {cfg['run_name']}")


if __name__ == "__main__":
    main()
