#!/usr/bin/env python
"""Step 1: materialize MRMR subsets locally from Hugging Face, skipping the `vision` column.

    uv run python scripts/index/01_download_mrmr.py                       # the four small subsets
    uv run python scripts/index/01_download_mrmr.py --subset negation --limit 20   # smoke run
    uv run python scripts/index/01_download_mrmr.py --subset knowledge --approve-large   # ~31 GB, ask first
"""

from __future__ import annotations

import logging

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.mrmr_data import download_subset

log = logging.getLogger("download")


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--approve-large", action="store_true", help="allow subsets listed as large (>10 GB)")
    args = p.parse_args()
    cfg, subsets, data_dir, _ = resolve(args)
    ds = cfg["dataset"]

    large = [s for s in subsets if s in ds["large_subsets"]]
    if large and not args.approve_large:
        raise SystemExit(
            f"subset(s) {large} are >10 GB of images; rerun with --approve-large after getting the OK"
        )

    rows = []
    for subset in subsets:
        stats = download_subset(
            ds["hf_org"],
            subset,
            data_dir / subset,
            max_image_side=ds["max_image_side"],
            query_max_image_side=ds.get("query_max_image_side"),
            limit=args.limit,
            expected_corpus=ds["expected_corpus_size"].get(subset),
            expected_queries=ds["expected_query_size"].get(subset),
        )
        rows.append((subset, stats))

    print(f"\n{'subset':10s} {'docs':>7s} {'queries':>8s} {'qrels':>6s} {'doc_img':>8s} {'q_img':>6s} {'uniq_img':>9s} {'read_MB':>9s} {'file_MB':>9s}")
    for subset, s in rows:
        print(
            f"{subset:10s} {s.corpus_rows:7d} {s.query_rows:8d} {s.qrels_rows:6d} {s.corpus_images:8d} "
            f"{s.query_images:6d} {s.unique_images:9d} {s.read_bytes / 1e6:9.0f} {s.file_bytes / 1e6:9.0f}"
        )
    print(f"\nwritten under {data_dir}")


if __name__ == "__main__":
    main()
