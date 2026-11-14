import json

import pytest

from mmrqr.train.target_audit import (
    TargetPair,
    extract_numbers,
    jaccard_similarity,
    load_evqa_pairs,
    load_mrmr_pairs,
    load_stackexchange_pairs,
    number_retention,
    pair_metrics,
    query_token_retention,
    render_markdown,
    summarize,
    summarize_pairs,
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
    assert extract_numbers("[Image 1: a 12.5-volt circuit]") == ["12.5"]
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


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_stackexchange_loader_uses_captions_and_is_deterministic(tmp_path):
    records = [
        {
            "id": f"site-{index}",
            "text": "What is shown? <image 1>",
            "images": [{"n": 1, "sha1": "abc", "path": "images/x.png"}],
            "answer": {"text": f"accepted answer {index}"},
        }
        for index in range(5)
    ]
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, records)

    first = load_stackexchange_pairs(path, {"abc": "a red circuit"}, "[Image {n}: {caption}]", limit=2, seed=7)
    second = load_stackexchange_pairs(path, {"abc": "a red circuit"}, "[Image {n}: {caption}]", limit=2, seed=7)

    assert first == second and len(first) == 2
    assert all("[Image 1: a red circuit]" in pair.query for pair in first)
    assert all(pair.dataset == "stackexchange" and pair.subset is None for pair in first)


def test_evqa_loader_uses_gold_wikipedia_section_and_captions(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(
        path,
        [
            {
                "id": "evqa-1",
                "text": "<image 1> What landmark is this?",
                "images": [{"n": 1, "sha1": "landmark"}],
                "answer": {"id": "wiki-1", "text": "A gold Wikipedia section about the landmark."},
                "gold_answer": "Example landmark",
            }
        ],
    )

    pairs = load_evqa_pairs(path, {"landmark": "a stone tower"}, "[Image {n}: {caption}]")

    assert len(pairs) == 1
    assert pairs[0].dataset == "evqa" and pairs[0].subset is None
    assert "[Image 1: a stone tower]" in pairs[0].query
    assert pairs[0].target == "A gold Wikipedia section about the landmark."


def test_mrmr_loader_keeps_one_pair_per_positive_qrel(tmp_path):
    subset_dir = tmp_path / "knowledge"
    _write_jsonl(
        subset_dir / "queries.jsonl",
        [{"id": "q1", "text": "Question <image 1>", "images": [{"n": 1, "sha1": "q"}]}],
    )
    _write_jsonl(
        subset_dir / "corpus.jsonl",
        [
            {"id": "d1", "text": "Gold one", "images": []},
            {"id": "d2", "text": "Gold two <image 1>", "images": [{"n": 1, "sha1": "d"}]},
            {"id": "d3", "text": "Not relevant", "images": []},
        ],
    )
    (subset_dir / "qrels.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t1\nq1\td3\t0\n"
    )

    pairs = load_mrmr_pairs(
        tmp_path,
        "knowledge",
        {"q": "query diagram", "d": "document diagram"},
        "[Image {n}: {caption}]",
    )

    assert [pair.pair_id for pair in pairs] == ["q1:d1", "q1:d2"]
    assert all(pair.dataset == "mrmr" and pair.subset == "knowledge" for pair in pairs)
    assert "query diagram" in pairs[0].query
    assert "document diagram" in pairs[1].target


def test_summary_and_markdown_keep_groups_separate():
    pairs = [
        TargetPair("s1", "stackexchange", "short query", "short answer"),
        TargetPair("e1", "evqa", "short query", "a gold Wikipedia section"),
        TargetPair("q1:d1", "mrmr", "short query", "a much longer gold document", "knowledge"),
    ]
    summary = summarize_pairs(pairs)
    markdown = render_markdown(summary)

    assert set(summary) == {"stackexchange", "evqa", "mrmr/knowledge"}
    assert summary["stackexchange"]["pairs"] == 1
    assert summary["mrmr/knowledge"]["metrics"]["target_words"]["median"] == 5
    assert "| stackexchange |" in markdown
    assert "| evqa |" in markdown
    assert "| mrmr/knowledge |" in markdown
