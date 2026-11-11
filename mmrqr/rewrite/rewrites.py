"""Rewritten-query files and how they combine with the original query at retrieval time.

A rewrite file is JSONL with at least {"query_id", "text"}; one file per subset
(results/rewrites/<model>/<subset>.jsonl). Ways to use a rewrite as the stage-2 query:

    replace  the rewrite is the query (MRMR Appendix F.3 / BRIGHT: "replacing the original queries
             with MLLM-generated reasoning traces")
    append   original assembled query (text + query-image captions) + "\\n" + rewrite
    guarded use the rewrite only when it retains the detected evidence anchors
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..common.answer_tags import PARTS, completion_part
from .anchor_guard import AnchorSet, guard_rewrite

log = logging.getLogger(__name__)

MODES = ("replace", "append", "guarded")


def load_rewrites(path: str | Path, part: str = "whole") -> dict[str, str]:
    """query_id -> rewritten text. Later lines win, so an appended rerun overrides earlier output.

    `part="answer"` (a policy trained with `reward.completion_part: answer`, the think_answer prompt) keeps only the text
    inside `<answer> … </answer>`; a rewrite without a closed pair becomes "" and `apply_rewrite` then uses the original
    query, as the reward scored it as empty.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[str(rec["query_id"])] = rec["text"]
    if part != "whole":
        kept = {q: completion_part(t, part) for q, t in out.items()}
        malformed = sum(1 for q, t in kept.items() if t is None and (out[q] or "").strip())
        if malformed:
            log.warning("%s: %d/%d rewrites have no closed <answer> pair; the original query stands in for them", path, malformed, len(out))
        out = {q: (t or "") for q, t in kept.items()}
    return out


def apply_rewrite(
    original: str, rewrite: str | None, mode: str, *,
    anchors: AnchorSet | None = None, max_edit_ratio: float = 0.5,
) -> str:
    """Query text to retrieve with. A missing or empty rewrite falls back to the original query."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "guarded":
        if anchors is None:
            raise ValueError("guarded mode requires evidence anchors for the original query")
        return guard_rewrite(original, rewrite, anchors, max_edit_ratio).text
    rewrite = (rewrite or "").strip()
    if not rewrite:
        return original
    if mode == "replace":
        return rewrite
    return f"{original.strip()}\n{rewrite}" if original.strip() else rewrite
