#!/usr/bin/env python
"""Compare training targets from StackExchange and E-VQA with MRMR gold documents.

Examples:
    uv run python scripts/train/02_audit_targets.py --subset knowledge --limit 20
    uv run python scripts/train/02_audit_targets.py --subset knowledge theorem --limit 1000
    uv run python scripts/train/02_audit_targets.py --evqa data/evqa/train.jsonl --subset knowledge --limit 1000

`--limit` is applied independently to StackExchange, E-VQA, and each MRMR subset. Sampling is uniform and deterministic.
The output contains aggregate and per-pair metrics; source query and document text is not copied into results.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from mmrqr.common.config import ArtifactLayout, REPO_ROOT, load_config
from mmrqr.index.captioning import CaptionCache
from mmrqr.train.target_audit import (
    load_evqa_pairs,
    load_mrmr_pairs,
    load_stackexchange_pairs,
    pair_metrics,
    render_markdown,
    summarize_pairs,
)

log = logging.getLogger("audit_targets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--stackexchange", default="data/stackexchange/train.jsonl")
    parser.add_argument("--evqa", default=None, help="optional E-VQA train JSONL, for example data/evqa/train.jsonl")
    parser.add_argument("--mrmr-dir", default=None, help="default: paths.data_dir from configs/index.yaml")
    parser.add_argument("--subset", nargs="+", default=["knowledge"])
    parser.add_argument("--limit", type=int, default=1000, help="sample size per dataset/subset; omit with --all")
    parser.add_argument("--all", action="store_true", help="use every available pair")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/data_audit")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    available = set(cfg["dataset"]["subsets"])
    unknown = set(args.subset) - available
    if unknown:
        raise SystemExit(f"unknown MRMR subsets {sorted(unknown)}; choose from {sorted(available)}")

    stackexchange = Path(args.stackexchange)
    if not stackexchange.is_absolute():
        stackexchange = REPO_ROOT / stackexchange
    evqa = Path(args.evqa) if args.evqa else None
    if evqa is not None and not evqa.is_absolute():
        evqa = REPO_ROOT / evqa
    mmr_dir = Path(args.mrmr_dir) if args.mrmr_dir else Path(cfg["paths"]["data_dir"])
    if not mmr_dir.is_absolute():
        mmr_dir = REPO_ROOT / mmr_dir
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    layout = ArtifactLayout(cfg["paths"]["artifacts_dir"], cfg["captioning"]["model"])
    captions = CaptionCache(layout.captions_file).captions
    template = cfg["text_assembly"]["image_template"]
    limit = None if args.all else args.limit

    pairs = load_stackexchange_pairs(stackexchange, captions, template, limit=limit, seed=args.seed)
    log.info("StackExchange: %d sampled question-answer pairs", len(pairs))
    if evqa is not None:
        evqa_pairs = load_evqa_pairs(evqa, captions, template, limit=limit, seed=args.seed)
        log.info("E-VQA: %d sampled image-question/Wikipedia-section pairs", len(evqa_pairs))
        pairs.extend(evqa_pairs)
    for offset, subset in enumerate(args.subset, start=1):
        subset_pairs = load_mrmr_pairs(
            mmr_dir,
            subset,
            captions,
            template,
            limit=limit,
            seed=args.seed + offset,
        )
        log.info("MRMR/%s: %d sampled positive query-document pairs", subset, len(subset_pairs))
        pairs.extend(subset_pairs)

    summary = summarize_pairs(pairs)
    payload = {
        "settings": {
            "stackexchange": str(stackexchange),
            "evqa": str(evqa) if evqa is not None else None,
            "mrmr_dir": str(mmr_dir),
            "subsets": args.subset,
            "limit_per_group": limit,
            "seed": args.seed,
            "caption_file": str(layout.captions_file),
        },
        "summary": summary,
        "pairs": [pair_metrics(pair) for pair in pairs],
    }
    json_path = out_dir / "target_alignment.json"
    markdown_path = out_dir / "target_alignment.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    markdown_path.write_text(render_markdown(summary))
    print(markdown_path.read_text())
    print(f"wrote {json_path} and {markdown_path}")


if __name__ == "__main__":
    main()
