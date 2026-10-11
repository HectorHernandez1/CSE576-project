#!/usr/bin/env python
"""Build the MM-RQR training set: StackExchange questions with images + accepted answer (config `training_data`).

    uv run python scripts/train/01_build_stackexchange.py --list-sites
    uv run python scripts/train/01_build_stackexchange.py --site 3dprinting.stackexchange.com --limit 200   # smoke run
    uv run python scripts/train/01_build_stackexchange.py                                                   # all sites, then merge

Per-site files are resumable (data/stackexchange/<site>.jsonl + .done); the merge into train.jsonl / dev.jsonl
reruns from them every time. Images land in data/stackexchange/images/<sha1>.<ext>. Each site is scanned in full
(text only), then images are fetched for a seeded random sample of its candidates until max_per_site are kept.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.train.stackexchange import (
    Filters,
    build_site,
    is_meta_site,
    list_sites,
    load_mmbright_ids,
    merge_sites,
    mmbright_domain_site,
)

log = logging.getLogger("build_se")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--out-dir", default=None, help="default: config training_data.out_dir")
    p.add_argument("--site", nargs="+", default=None, help="sites to build (default: all non-meta sites minus exclude_sites)")
    p.add_argument("--limit", type=int, default=None, help="rows to read per site (smoke runs; no .done marker)")
    p.add_argument("--max-per-site", type=int, default=None, help="questions kept per site (default: config training_data.max_per_site)")
    p.add_argument("--workers", type=int, default=None, help="parallel image downloads (default: config download_workers)")
    p.add_argument("--rate", type=float, default=None, help="image requests per second over all workers (default: config download_rate)")
    p.add_argument("--no-merge", action="store_true", help="build per-site files only")
    p.add_argument("--merge-only", action="store_true", help="only rebuild train/dev from existing per-site files")
    p.add_argument("--list-sites", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)["training_data"]
    out_dir = Path(args.out_dir or cfg["out_dir"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    all_sites = list_sites()
    if args.list_sites:
        print("\n".join(all_sites))
        return
    excluded = set(cfg.get("exclude_sites", []))
    sites = args.site or [s for s in all_sites if not is_meta_site(s) and s not in excluded]
    unknown = set(sites) - set(all_sites)
    if unknown:
        raise SystemExit(f"unknown sites {sorted(unknown)}; see --list-sites")

    mb = cfg["mmbright"]
    for d in mb["domains"]:
        site = mmbright_domain_site(d, mb.get("site_overrides", {}))
        if site not in all_sites:
            log.warning("MM-BRIGHT domain %r maps to %r, which is not in the dump (site opened later?); nothing to exclude", d, site)

    if not args.merge_only:
        exclude = load_mmbright_ids(mb["domains"], mb.get("site_overrides", {}))
        log.info("MM-BRIGHT exclusion set: %d (site, qid) pairs", len(exclude))
        filters = Filters(**cfg["filters"])
        cap = args.max_per_site or cfg.get("max_per_site")
        rows = []
        t0 = time.time()
        for site in sites:
            t1 = time.time()
            s = build_site(site, out_dir, filters, exclude, max_image_side=cfg.get("max_image_side"),
                           limit=args.limit, workers=args.workers or cfg.get("download_workers", 4),
                           rate=args.rate or cfg.get("download_rate", 8.0), max_records=cap)
            rows.append((site, s, time.time() - t1))
        print(f"\n{'site':40s} {'rows':>8s} {'cand':>7s} {'mmb':>5s} {'imgfail':>8s} {'thrott':>6s} {'kept':>7s} {'images':>7s} {'sec':>6s}")
        for site, s, dt in rows:
            print(f"{site:40s} {s.rows:8d} {s.candidates:7d} {s.excluded_mmbright:5d} {s.image_failed:8d} {s.throttled:6d} {s.kept:7d} {s.images:7d} {dt:6.0f}")
        print(f"total kept: {sum(s.kept for _, s, _ in rows)} in {time.time() - t0:.0f} s")
        throttled = [site for site, s, _ in rows if s.throttled]
        if throttled:
            print(f"rate-limited (not marked done, rerun to finish): {len(throttled)} sites: {' '.join(throttled)}")

    if args.no_merge or args.limit:
        return
    m = merge_sites(out_dir, sites, args.max_per_site or cfg.get("max_per_site"), cfg["dev_fraction"],
                    max_aspect_ratio=cfg["filters"].get("max_aspect_ratio"))
    print(f"\nmerged {len(m.per_site)} sites -> train {m.train}, dev {m.dev} (cap {args.max_per_site or cfg.get('max_per_site')} per site, "
          f"{m.dropped} dropped for an image over {cfg['filters'].get('max_aspect_ratio')}:1)")
    for site, n in sorted(m.per_site.items(), key=lambda x: -x[1])[:15]:
        print(f"  {site:40s} {n:6d}")
    print(f"written under {out_dir}")


if __name__ == "__main__":
    main()
