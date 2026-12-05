#!/usr/bin/env python
"""Export hash-bound, portable guard inputs from saved rewrites and captioned queries on CPU."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout, REPO_ROOT
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import query_text
from mmrqr.index.captioning import CaptionCache
from mmrqr.rewrite.anchor_analysis import analyze_snapshot
from mmrqr.rewrite.anchor_guard import anchors_for_query, load_anchor_records


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--anchors", required=True, type=Path, help="saved anchor JSONL directory")
    p.add_argument("--candidate", required=True, nargs=2, action="append", metavar=("LABEL", "REWRITE_DIR"))
    p.add_argument("--captioner", default=None)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    try:
        if len(subsets) != 1:
            raise ValueError("export one subset per snapshot")
        if args.limit is not None and args.limit <= 0:
            raise ValueError("--limit must be positive")
        if args.out.exists():
            raise FileExistsError("snapshot already exists; choose a new output path")
        labels = [label for label, _ in args.candidate]
        if len(set(labels)) != len(labels):
            raise ValueError("candidate labels must be unique")
        subset = subsets[0]
        _, queries, _ = load_subset(data_dir, subset)
        if args.limit:
            queries = queries[:args.limit]
        expected = {str(query["id"]) for query in queries}
        if len(expected) != len(queries):
            raise ValueError("duplicate source query IDs")
        captioner = args.captioner or cfg["captioning"]["model"]
        cache = CaptionCache(ArtifactLayout(artifacts_dir, captioner).captions_file)
        records = load_anchor_records(REPO_ROOT / args.anchors / f"{subset}.jsonl")
        rewrites = {}
        for label, folder in args.candidate:
            path = REPO_ROOT / folder / f"{subset}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            mapping = {str(row["query_id"]): row for row in rows}
            if len(mapping) != len(rows) or not expected <= mapping.keys():
                raise ValueError(f"{label}: duplicate IDs or missing requested queries")
            rewrites[label] = mapping
        cases = []
        for query in queries:
            qid = str(query["id"])
            original = query_text(query, cache.captions, cfg["text_assembly"]["image_template"])
            anchors = anchors_for_query(records, qid, original)
            cases.append({"query_id": qid, "original": original, "source_sha256": records[qid].source_sha256,
                          "anchors": {key: list(values) for key, values in asdict(anchors).items()}, "rewrites": {label: rows[qid] for label, rows in rewrites.items()}})
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
        snapshot = {"schema_version": 1, "subset": subset, "settings": cfg["anchor_guard"], "cases": cases,
                    "source_commit": git.stdout.strip() if git.returncode == 0 else None}
        analyze_snapshot(snapshot)  # Validate joins, hashes, settings and generation counts before writing.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        p.error(str(error))
    print(f"Exported {len(cases)} queries and {len(labels)} candidates to {args.out}; no models loaded.")


if __name__ == "__main__":
    main()
