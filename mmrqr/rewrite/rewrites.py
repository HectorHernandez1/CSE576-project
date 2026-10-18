"""Rewritten-query files and how they combine with the original query at retrieval time.

A rewrite file is JSONL with at least {"query_id", "text"}; one file per subset
(results/rewrites/<model>/<subset>.jsonl). Two ways to use a rewrite as the stage-2 query:

    replace  the rewrite is the query (MRMR Appendix F.3 / BRIGHT: "replacing the original queries
             with MLLM-generated reasoning traces")
    append   original assembled query (text + query-image captions) + "\\n" + rewrite

Only replace is reported and compared (README "Results: query rewriting"). Append is kept here because it is a
one-line variant that may help once the rewriter is trained, but it is not scored by the eval scripts for now.
"""

from __future__ import annotations

import json
from pathlib import Path

MODES = ("replace", "append")


def load_rewrites(path: str | Path) -> dict[str, str]:
    """query_id -> rewritten text. Later lines win, so an appended rerun overrides earlier output."""
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[str(rec["query_id"])] = rec["text"]
    return out


def apply_rewrite(original: str, rewrite: str | None, mode: str) -> str:
    """Query text to retrieve with. A missing or empty rewrite falls back to the original query."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    rewrite = (rewrite or "").strip()
    if not rewrite:
        return original
    if mode == "replace":
        return rewrite
    return f"{original.strip()}\n{rewrite}" if original.strip() else rewrite
