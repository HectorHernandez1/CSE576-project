from mmrqr.rewrite.prompted_vlm import build_content
from mmrqr.rewrite.rewrites import apply_rewrite, load_rewrites

IMGS = [{"n": 1, "sha1": "aaa", "path": "images/a.png"}, {"n": 2, "sha1": "bbb", "path": "images/b.png"}]


def kinds(content):
    return [c["type"] if c["type"] == "image" else c["text"] for c in content]


def test_numbered_placeholders_interleave_images_in_place():
    content, order = build_content("Look at <image 2> then <image 1>.", IMGS)
    assert kinds(content) == ["Look at", "image", "then", "image", "."]
    assert order == [2, 1]


def test_bare_placeholder_takes_next_image_and_unreferenced_go_first():
    content, order = build_content("Case: <image>", IMGS)
    assert kinds(content) == ["image", "Case:", "image"]
    assert order == [2, 1]


def test_no_placeholder_puts_images_before_text():
    content, order = build_content("Only text.", IMGS[:1])
    assert kinds(content) == ["image", "Only text."]
    assert order == [1]


def test_image_only_query_and_text_only_query():
    assert build_content("", IMGS[:1]) == ([{"type": "image"}], [1])
    assert build_content("Plain question", []) == ([{"type": "text", "text": "Plain question"}], [])


def test_placeholder_without_image_stays_literal():
    content, order = build_content("See <image 3>.", IMGS[:1])
    assert kinds(content) == ["image", "See <image 3>."]
    assert order == [1]


def test_apply_rewrite_modes():
    assert apply_rewrite("orig", "new", "replace") == "new"
    assert apply_rewrite("orig", "new", "append") == "orig\nnew"
    assert apply_rewrite("orig", "", "replace") == "orig"      # empty rewrite falls back
    assert apply_rewrite("", "new", "append") == "new"


def test_load_rewrites_last_line_wins(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"query_id": "1", "text": "a"}\n{"query_id": 2, "text": "b"}\n{"query_id": "1", "text": "c"}\n')
    assert load_rewrites(f) == {"1": "c", "2": "b"}


def test_load_rewrites_answer_part_falls_back_to_the_original_query(tmp_path):
    """A policy trained with reward.completion_part=answer is scored on its <answer> text (eval_stage2.py --rewrite-part
    answer); a rewrite without a closed pair becomes "" so apply_rewrite uses the original query, as the reward saw it."""
    f = tmp_path / "x.jsonl"
    f.write_text('{"query_id": "1", "text": "<think>t</think><answer>snake diet</answer>"}\n'
                 '{"query_id": "2", "text": "<think>unclosed"}\n{"query_id": "3", "text": ""}\n')
    assert load_rewrites(f) == {"1": "<think>t</think><answer>snake diet</answer>", "2": "<think>unclosed", "3": ""}
    rw = load_rewrites(f, part="answer")
    assert rw == {"1": "snake diet", "2": "", "3": ""}
    assert apply_rewrite("orig", rw["2"], "replace") == "orig" and apply_rewrite("orig", rw["1"], "append") == "orig\nsnake diet"
    import pytest

    with pytest.raises(ValueError, match="part must be"):
        load_rewrites(f, part="draft")
