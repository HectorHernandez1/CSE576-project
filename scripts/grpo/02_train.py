#!/usr/bin/env python
"""GRPO step 2: train the stage-1 rewriter (configs/grpo.yaml) and write the merged policy under runs/grpo/<run>/.

    uv run python scripts/grpo/02_train.py --smoke                      # 3 tiny steps end to end (~5 min)
    nohup uv run python scripts/grpo/02_train.py > runs/grpo/3b_first/train.log 2>&1 &
    uv run python scripts/grpo/02_train.py --resume                     # continue from the last checkpoint
    uv run python scripts/grpo/02_train.py --run-name 3b_append --set reward.score=append grpo.max_steps=600
    uv run python scripts/grpo/02_train.py --run-name <run>_s600 --resume --set ... grpo.max_steps=600
        # continue a finished run under a new name: runs/grpo/<run>_s600/ holds its last checkpoint-N/, its
        # config.resolved.json, completions/ and targets.npz first (docs/grpo_runs.md, runs 30 and 31)

Needs the train extra installed (`uv sync --extra train`) and the training set built and captioned.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import logging

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.train.grpo.run import STOPPED_EARLY, run_dir_for, train

log = logging.getLogger("grpo")


def parse_override_value(raw: str):
    """A `--set` value as a YAML scalar (600 -> int, null -> None, true -> bool), with one repair: PyYAML reads
    exponents without a dot, `5e-6` or `1e-6`, as *strings*, and a string learning rate crashes the optimizer at
    step 1 (run 8 on Sol, Oct 25, 2026: `--set grpo.learning_rate=5e-6`). Such strings become floats here."""
    import re

    import yaml

    if raw.strip().lower() in {"yes", "no", "on", "off"}:  # YAML 1.1 booleans; here they are strings ("eval_strategy=no")
        return raw.strip()
    value = yaml.safe_load(raw)
    if isinstance(value, (dict, list)):  # "Task: a=b" would become a dict; a --set value is always a scalar
        return raw
    if isinstance(value, str) and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)", value.strip()):
        return float(value)
    return value


RESUME_MAY_CHANGE = {("grpo", "max_steps"), ("run_name",)}   # the step budget; the name of a continued run


def refuse_changed_settings_on_resume(cfg: dict, resolved: Path) -> None:
    """A resumed run restores the optimizer and scheduler from the checkpoint and reuses its reward targets, so a
    `--set` that changes anything but the step budget would be half-applied and misrecorded. Compare against the
    run's own resolved config and stop if they differ. run.py writes that file as `{"grpo": <config>, "smoke": bool}`
    (03_eval_policy.sh reads `["grpo"]`); until Nov 9, 2026 this read it as the bare config, so every real resume
    was refused with the whole key list (runs 30 and 31, the first continuations of finished runs, hit it). A key the
    config gained after the checkpoint was written is not a change while it is at its off value (0, false, null, ""):
    run 30's second attempt was refused over `reward.length_floor_*`, added at 0 everywhere by commit 8116058."""
    import json

    if not resolved.exists():
        return
    old = json.load(open(resolved))
    if set(old) == {"grpo", "smoke"}:   # the shape run.py writes; the bare config is accepted too
        old = old["grpo"]

    def flat(d, prefix=()):
        for k, v in d.items():
            if k.startswith("_"):
                continue
            if isinstance(v, dict):
                yield from flat(v, prefix + (k,))
            else:
                yield prefix + (k,), v

    a, b = dict(flat(old)), dict(flat({k: v for k, v in cfg.items() if k != "paths"}))
    a = {k: v for k, v in a.items() if k[0] != "paths"}

    def new_and_off(k):   # a knob added to the config since the checkpoint, left off
        return k not in a and b.get(k) in (0, 0.0, False, None, "")

    changed = sorted(k for k in a.keys() | b.keys()
                     if a.get(k) != b.get(k) and k not in RESUME_MAY_CHANGE and not new_and_off(k))
    if changed:
        raise SystemExit("--resume with changed settings (the checkpoint's optimizer state and reward targets would not "
                         f"match): {['.'.join(k) for k in changed]}. Use a new --run-name, or drop the --set.")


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
        cfg.setdefault("_set_keys", {}).setdefault(parts[0], []).append(parts[-1])  # run.py: smoke keeps these


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "grpo.yaml"))
    p.add_argument("--index-config", default=None, help="default: configs/index.yaml")
    p.add_argument("--run-name", default=None, help="override run_name (outputs under runs/grpo/<run-name>)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any config key, e.g. grpo.max_steps=600")
    p.add_argument("--smoke", action="store_true", help="3 tiny steps on 64 examples to prove the loop runs")
    p.add_argument("--resume", action="store_true", help="resume from the last checkpoint of this run")
    p.add_argument("--stop-after", type=int, default=None, metavar="STEPS",
                   help="end this job at the first checkpoint at least STEPS steps after its start (exit status 75, "
                        "nothing merged); --resume continues. For a run longer than one job's time limit")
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
    if args.resume:
        refuse_changed_settings_on_resume(cfg, run_dir_for(cfg) / "config.resolved.json")
    merged = train(cfg, index_cfg, smoke=args.smoke, resume=args.resume, stop_after=args.stop_after)
    if merged is None:
        print(f"\nstopped at a checkpoint (--stop-after {args.stop_after}); continue with --resume")
        raise SystemExit(STOPPED_EARLY)
    print(f"\nmerged policy: {merged}\nnext: scripts/grpo/03_eval_policy.sh {cfg['run_name']}")


if __name__ == "__main__":
    main()
