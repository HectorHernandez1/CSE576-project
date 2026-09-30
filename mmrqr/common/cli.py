"""Shared argparse flags for the pipeline scripts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import REPO_ROOT, load_config


def common_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="YAML config (default: configs/index.yaml)")
    p.add_argument("--subset", nargs="+", default=None, help="MRMR subsets (default: config default_subsets)")
    p.add_argument("--limit", type=int, default=None, help="process only the first N rows per file (smoke runs)")
    p.add_argument("--data-dir", default=None, help="override paths.data_dir")
    p.add_argument("--artifacts-dir", default=None, help="override paths.artifacts_dir")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def resolve(args: argparse.Namespace) -> tuple[dict, list[str], Path, Path]:
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(args.config)
    subsets = args.subset or cfg["dataset"]["default_subsets"]
    unknown = set(subsets) - set(cfg["dataset"]["subsets"])
    if unknown:
        raise SystemExit(f"unknown subsets {sorted(unknown)}; choose from {cfg['dataset']['subsets']}")
    data_dir = _abs(args.data_dir) if args.data_dir else cfg["paths"]["data_dir"]
    artifacts_dir = _abs(args.artifacts_dir) if args.artifacts_dir else cfg["paths"]["artifacts_dir"]
    return cfg, subsets, data_dir, artifacts_dir


def _abs(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path
