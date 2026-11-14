"""Metrics for comparing retrieval-training targets across datasets."""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..common.evaluation import load_qrels
from ..common.mrmr_data import load_subset
from ..common.text_assembly import doc_text, query_text

TOKEN_RE = re.compile(r"\b[\w]+(?:[.-][\w]+)*\b", re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)")
IMAGE_LABEL_NUMBER_RE = re.compile(r"(\[image\s+)\d+(:)", re.IGNORECASE)


@dataclass(frozen=True)
class TargetPair:
    """One query and the document-like target that should be retrieved for it."""

    pair_id: str
    dataset: str
    query: str
    target: str
    subset: str | None = None


METRIC_FIELDS = (
    "query_words",
    "target_words",
    "target_query_length_ratio",
    "jaccard",
    "query_token_retention",
    "number_retention",
)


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
    # Image numbers are assembly metadata, not semantic quantities from the
    # source query/document. Keep numbers that occur inside the caption itself.
    without_image_indices = IMAGE_LABEL_NUMBER_RE.sub(r"\1\2", text)
    return NUMBER_RE.findall(without_image_indices.lower())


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


def _sample_jsonl(path: Path, limit: int | None, seed: int) -> list[dict]:
    """Read every record or take a deterministic, uniform reservoir sample without loading the file at once."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    rng = random.Random(seed)
    sample: list[tuple[int, dict]] = []
    seen = 0
    with open(path) as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            record = json.loads(line)
            seen += 1
            if limit is None or len(sample) < limit:
                sample.append((index, record))
                continue
            replacement = rng.randrange(seen)
            if replacement < limit:
                sample[replacement] = (index, record)
    return [record for _, record in sorted(sample)]


def _sample_pairs(pairs: list[TargetPair], limit: int | None, seed: int) -> list[TargetPair]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if limit is None or len(pairs) <= limit:
        return pairs
    indices = sorted(random.Random(seed).sample(range(len(pairs)), limit))
    return [pairs[index] for index in indices]


def load_stackexchange_pairs(
    path: str | Path,
    captions: Mapping[str, str],
    image_template: str,
    limit: int | None = None,
    seed: int = 0,
) -> list[TargetPair]:
    """StackExchange question -> accepted-answer pairs, matching the trainer's captioned query text."""
    records = _sample_jsonl(Path(path), limit, seed)
    return [
        TargetPair(
            pair_id=str(record["id"]),
            dataset="stackexchange",
            query=query_text(record, captions, image_template),
            target=str(record["answer"]["text"]),
        )
        for record in records
        if str(record.get("text", "")).strip() and str(record.get("answer", {}).get("text", "")).strip()
    ]


def load_evqa_pairs(
    path: str | Path,
    captions: Mapping[str, str],
    image_template: str,
    limit: int | None = None,
    seed: int = 0,
) -> list[TargetPair]:
    """E-VQA image-question -> gold-Wikipedia-section pairs used by GRPO."""
    records = _sample_jsonl(Path(path), limit, seed)
    return [
        TargetPair(
            pair_id=str(record["id"]),
            dataset="evqa",
            query=query_text(record, captions, image_template),
            target=str(record["answer"]["text"]),
        )
        for record in records
        if str(record.get("text", "")).strip() and str(record.get("answer", {}).get("text", "")).strip()
    ]


def load_mrmr_pairs(
    data_dir: str | Path,
    subset: str,
    captions: Mapping[str, str],
    image_template: str,
    limit: int | None = None,
    seed: int = 0,
) -> list[TargetPair]:
    """One MRMR query -> gold-document pair for every positive qrel in a subset."""
    corpus, queries, qrels_path = load_subset(Path(data_dir), subset)
    corpus_by_id = {str(record["id"]): record for record in corpus}
    queries_by_id = {str(record["id"]): record for record in queries}
    qrels = load_qrels(qrels_path)
    pairs: list[TargetPair] = []
    for query_id, documents in qrels.items():
        query = queries_by_id.get(query_id)
        if query is None:
            continue
        for document_id, score in documents.items():
            document = corpus_by_id.get(document_id)
            if score <= 0 or document is None:
                continue
            pairs.append(
                TargetPair(
                    pair_id=f"{query_id}:{document_id}",
                    dataset="mrmr",
                    subset=subset,
                    query=query_text(query, captions, image_template),
                    target=doc_text(document, captions, image_template),
                )
            )
    return _sample_pairs(pairs, limit, seed)


def summarize_pairs(pairs: Iterable[TargetPair]) -> dict[str, dict]:
    """Aggregate pair metrics separately for each dataset and MRMR subset."""
    grouped: dict[str, list[dict]] = {}
    for pair in pairs:
        label = pair.dataset if pair.subset is None else f"{pair.dataset}/{pair.subset}"
        grouped.setdefault(label, []).append(pair_metrics(pair))

    report: dict[str, dict] = {}
    for label, rows in grouped.items():
        target_words = [int(row["target_words"]) for row in rows]
        report[label] = {
            "pairs": len(rows),
            "metrics": {field: summarize(row[field] for row in rows) for field in METRIC_FIELDS},
            "target_under_50_words": sum(n < 50 for n in target_words) / len(rows),
            "target_under_100_words": sum(n < 100 for n in target_words) / len(rows),
            "target_under_200_words": sum(n < 200 for n in target_words) / len(rows),
        }
    return report


def render_markdown(summary: Mapping[str, dict]) -> str:
    """Compact comparison table suitable for a checked-in experiment report."""

    def median(group: Mapping, field: str) -> float:
        return float(group["metrics"][field].get("median", float("nan")))

    description = "Each MRMR row is one query–positive-document pair; StackExchange rows pair a question with its accepted answer."
    if "evqa" in summary:
        description += " E-VQA rows pair an image-question with its gold Wikipedia section."

    lines = [
        "# Training-target alignment audit",
        "",
        description,
        "Image placeholders are replaced with the same cached captions used by the retrieval and training pipelines.",
        "",
        "| dataset | pairs | query words | target words | target/query | Jaccard | query terms retained | numbers retained | target <100 words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in summary.items():
        number_summary = group["metrics"]["number_retention"]
        number_median = number_summary.get("median")
        number_cell = "n/a" if number_median is None else f"{100 * float(number_median):.1f}%"
        lines.append(
            f"| {label} | {group['pairs']} | {median(group, 'query_words'):.1f} | "
            f"{median(group, 'target_words'):.1f} | {median(group, 'target_query_length_ratio'):.2f} | "
            f"{median(group, 'jaccard'):.3f} | {100 * median(group, 'query_token_retention'):.1f}% | "
            f"{number_cell} | {100 * group['target_under_100_words']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "Values are medians except pair counts and the final percentage. Number retention excludes queries with no numbers.",
            "",
        ]
    )
    return "\n".join(lines)
