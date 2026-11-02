"""Metrics for comparing retrieval-training targets across datasets."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

TOKEN_RE = re.compile(r"\b[\w]+(?:[.-][\w]+)*\b", re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)")


@dataclass(frozen=True)
class TargetPair:
    """One query and the document-like target that should be retrieved for it."""

    pair_id: str
    dataset: str
    query: str
    target: str
    subset: str | None = None


def tokenize(text: str) -> list[str]:
    """Lowercase word and number tokens."""
    return TOKEN_RE.findall(text.lower())


def word_count(text: str) -> int:
    return len(tokenize(text))


def jaccard_similarity(query: str, target: str) -> float:
    query_tokens = set(tokenize(query))
    target_tokens = set(tokenize(target))
    union = query_tokens | target_tokens
    if not union:
        return 0.0
    return len(query_tokens & target_tokens) / len(union)


def query_token_retention(query: str, target: str) -> float:
    """Fraction of unique query tokens retained by the target."""
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    target_tokens = set(tokenize(target))
    return len(query_tokens & target_tokens) / len(query_tokens)


def extract_numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(text.lower())


def number_retention(query: str, target: str) -> float | None:
    """Fraction of query numbers retained; None when the query has no numbers."""
    query_numbers = set(extract_numbers(query))
    if not query_numbers:
        return None
    target_numbers = set(extract_numbers(target))
    return len(query_numbers & target_numbers) / len(query_numbers)


def pair_metrics(pair: TargetPair) -> dict[str, str | int | float | None]:
    """Alignment measurements for one query-target pair."""
    query_words = word_count(pair.query)
    target_words = word_count(pair.target)

    return {
        "id": pair.pair_id,
        "dataset": pair.dataset,
        "subset": pair.subset,
        "query_words": query_words,
        "target_words": target_words,
        "target_query_length_ratio": target_words / query_words if query_words else None,
        "jaccard": jaccard_similarity(pair.query, pair.target),
        "query_token_retention": query_token_retention(pair.query, pair.target),
        "number_retention": number_retention(pair.query, pair.target),
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty list")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")

    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(values: Iterable[float | int | None]) -> dict[str, float | int]:
    usable = [float(value) for value in values if value is not None]
    if not usable:
        return {"count": 0}

    return {
        "count": len(usable),
        "mean": sum(usable) / len(usable),
        "p10": percentile(usable, 0.10),
        "median": percentile(usable, 0.50),
        "p90": percentile(usable, 0.90),
    }
