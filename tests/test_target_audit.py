import pytest

from mmrqr.train.target_audit import (
    TargetPair,
    extract_numbers,
    jaccard_similarity,
    number_retention,
    pair_metrics,
    query_token_retention,
    summarize,
    tokenize,
    word_count,
)


def test_tokenize_and_word_count():
    text = "A 12.5-volt red circuit."
    assert tokenize(text) == ["a", "12.5-volt", "red", "circuit"]
    assert word_count(text) == 4


def test_overlap_metrics():
    query = "red car voltage"
    target = "the red car uses battery power"

    assert jaccard_similarity(query, target) == pytest.approx(2 / 7)
    assert query_token_retention(query, target) == pytest.approx(2 / 3)


def test_empty_query_metrics():
    assert jaccard_similarity("", "") == 0.0
    assert query_token_retention("", "target") == 0.0


def test_number_extraction_and_retention():
    assert extract_numbers("Use 12.5 volts and 3 cells") == ["12.5", "3"]
    assert number_retention("Use 12.5 volts and 3 cells", "A 12.5 volt supply") == 0.5
    assert number_retention("No numeric value", "Anything") is None


def test_summarize():
    result = summarize([1, 2, 3, 4, 5, None])
    assert result["count"] == 5
    assert result["mean"] == 3
    assert result["median"] == 3
    assert result["p10"] == pytest.approx(1.4)
    assert result["p90"] == pytest.approx(4.6)


def test_pair_metrics():
    pair = TargetPair(
        pair_id="example-1",
        dataset="test",
        subset="knowledge",
        query="red car voltage",
        target="the red car uses 12 volts",
    )

    result = pair_metrics(pair)

    assert result["id"] == "example-1"
    assert result["dataset"] == "test"
    assert result["subset"] == "knowledge"
    assert result["query_words"] == 3
    assert result["target_words"] == 6
    assert result["target_query_length_ratio"] == 2
    assert result["query_token_retention"] == pytest.approx(2 / 3)
    assert result["number_retention"] is None
