"""Direct query guard from Kotte and Arora (2026), Algorithm 1, adapted to MRMR."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

# Use the same word boundaries as the repo's BM25 analyzer before looking up
# analyzed forms. Keep original spellings for the model's preservation prompt.
_WORD = re.compile(r"(?u)\b\w\w+\b")
_DIGITS = re.compile(r"[0-9]+")
_IMAGE_LABEL = re.compile(r"\[image\s+\d+\s*(?::\s*([^\]]*))?\]|<image\s*\d*\s*>", re.IGNORECASE)
GUARD_CHECKS = ("both", "anchors", "edit", "none")

Analyzer = Callable[[list[str]], list[list[str]]]


@dataclass(frozen=True)
class AnchorSet:
    rare_terms: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    numerics: tuple[str, ...] = ()

    def prompt_values(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.rare_terms, *self.entities, *self.numerics)))


@dataclass(frozen=True)
class AnchorRecord:
    source_sha256: str
    anchors: AnchorSet


@dataclass(frozen=True)
class GuardDecision:
    text: str
    anchor_count: int
    missing_anchors: tuple[tuple[str, str], ...]
    edit_ratio: float | None
    reason: str


def evidence_text(text: str) -> str:
    """Keep caption text; omit the pipeline's artificial image numbers."""
    return " ".join(_IMAGE_LABEL.sub(lambda m: " " + (m[1] or "") + " ", text).split())


def document_frequencies(documents: Iterable[str], analyze: Analyzer) -> tuple[int, Counter[str]]:
    """Count documents containing each BM25 token, not total occurrences."""
    frequencies: Counter[str] = Counter()
    batch: list[str] = []
    count = 0
    for document in documents:
        batch.append(document)
        count += 1
        if len(batch) == 256:
            for tokens in analyze(batch):
                frequencies.update(set(tokens))
            batch = []
    if batch:
        for tokens in analyze(batch):
            frequencies.update(set(tokens))
    if not count:
        raise ValueError("cannot compute IDF from an empty corpus")
    return count, frequencies


def select_anchors(
    original: str,
    count: int,
    frequencies: Mapping[str, int],
    analyze: Analyzer,
    entities: Iterable[str],
    idf_threshold: float = 3.5,
) -> AnchorSet:
    reference = evidence_text(original)
    surfaces = list(dict.fromkeys(_WORD.findall(reference)))
    analyzed = analyze(surfaces) if surfaces else []
    rare = [
        surface for surface, terms in zip(surfaces, analyzed, strict=True)
        if any(frequencies.get(term, 0) == 0
               or math.log(count / frequencies[term]) > idf_threshold for term in terms)
    ]
    # NER runs over the same reference text; ignore empty spans.
    names = tuple(dict.fromkeys(entity.strip() for entity in entities if entity.strip()))
    return AnchorSet(tuple(rare), names, tuple(dict.fromkeys(_DIGITS.findall(reference))))


def query_sha256(original: str) -> str:
    return hashlib.sha256(original.encode("utf-8")).hexdigest()


def load_anchor_records(path: Path) -> dict[str, AnchorRecord]:
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            qid = str(item["query_id"])
            if qid in records:
                raise ValueError(f"{path}: duplicate query id {qid}")
            values = item["anchors"]
            for key in ("rare_terms", "entities", "numerics"):
                if not isinstance(values.get(key), list) or not all(
                    isinstance(value, str) and value.strip() for value in values[key]
                ):
                    raise ValueError(f"{path}: invalid {key} for query {qid}")
            anchors = AnchorSet(tuple(values["rare_terms"]), tuple(values["entities"]), tuple(values["numerics"]))
            records[qid] = AnchorRecord(item["source_sha256"], anchors)
    return records


def anchors_for_query(records: Mapping[str, AnchorRecord], qid: str, original: str) -> AnchorSet:
    if qid not in records:
        raise ValueError(f"no evidence anchors for query {qid}; rebuild the anchor file")
    record = records[qid]
    if record.source_sha256 != query_sha256(original):
        raise ValueError(f"query {qid} or its captions changed; rebuild the anchor file")
    return record.anchors


def token_edit_ratio(original: str, rewrite: str) -> float:
    """Token Levenshtein distance / max length, using case-folded whitespace tokens."""
    left, right = evidence_text(original).casefold().split(), evidence_text(rewrite).casefold().split()
    size = max(len(left), len(right))
    if not size:
        return 0.0
    if len(right) > len(left):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1] / size


def guard_rewrite(
    original: str, rewrite: str | None, anchors: AnchorSet, max_edit_ratio: float = 0.5,
    *, checks: str = "both",
) -> GuardDecision:
    """Apply selected checks for controlled ablations; both is the unchanged default.

    Every condition falls back for an empty rewrite. Reasons describe the first
    enabled failing check (anchors before edit). The edit ratio is measured for
    every nonempty rewrite; missing_anchors lists anchor-triggered rejections,
    not an independent diagnostic of disabled checks.
    """
    if checks not in GUARD_CHECKS:
        raise ValueError(f"unknown guard checks {checks!r}; choose from {GUARD_CHECKS}")
    rewrite = (rewrite or "").strip()
    count = len(anchors.prompt_values())
    if not rewrite:
        return GuardDecision(original, count, (), None, "missing_rewrite")

    folded = evidence_text(rewrite).casefold()
    digits = set(_DIGITS.findall(folded))
    missing = tuple(
        (kind, anchor)
        for kind, values in (("rare_term", anchors.rare_terms), ("entity", anchors.entities),
                             ("numeric", anchors.numerics))
        for anchor in values
        if (anchor not in digits if kind == "numeric" else anchor.casefold() not in folded)
    )
    ratio = token_edit_ratio(original, rewrite)
    if checks in {"both", "anchors"} and missing:
        return GuardDecision(original, count, missing, ratio, "missing_anchor")
    if checks in {"both", "edit"} and ratio > max_edit_ratio:
        return GuardDecision(original, count, (), ratio, "edit_limit")
    return GuardDecision(rewrite, count, (), ratio, "kept_rewrite")
