from mmrqr.common.text_assembly import assemble_text, doc_text, query_text


CAPS = {"aaa": "a circuit with two resistors", "bbb": "a bar chart"}


def test_placeholder_substituted_in_place():
    imgs = [{"n": 1, "sha1": "aaa"}]
    out = assemble_text("Find <image 1> the current.", imgs, CAPS)
    assert out == "Find [Image 1: a circuit with two resistors] the current."


def test_images_without_placeholder_are_appended_in_order():
    imgs = [{"n": 1, "sha1": "aaa"}, {"n": 2, "sha1": "bbb"}]
    out = assemble_text("Question text only.", imgs, CAPS)
    assert out == "Question text only. [Image 1: a circuit with two resistors] [Image 2: a bar chart]"


def test_missing_caption_renders_bare_marker():
    imgs = [{"n": 1, "sha1": "zzz"}]
    assert assemble_text("See <image 1>.", imgs, CAPS) == "See [Image 1]."


def test_placeholder_without_image_is_left_alone():
    assert assemble_text("See <image 3>.", [], CAPS) == "See <image 3>."


def test_case_and_whitespace_insensitive_placeholder():
    imgs = [{"n": 2, "sha1": "bbb"}]
    assert assemble_text("<IMAGE  2> shows it", imgs, CAPS) == "[Image 2: a bar chart] shows it"


def test_none_text_with_only_images():
    imgs = [{"n": 1, "sha1": "aaa"}]
    assert assemble_text(None, imgs, CAPS) == "[Image 1: a circuit with two resistors]"


def test_custom_template_and_record_helpers():
    rec = {"text": "<image 1>", "images": [{"n": 1, "sha1": "bbb"}]}
    assert doc_text(rec, CAPS, template="({n}) {caption}") == "(1) a bar chart"
    assert query_text(rec, CAPS) == "[Image 1: a bar chart]"


def test_bare_placeholders_consume_images_in_order():
    imgs = [{"n": 1, "sha1": "aaa"}, {"n": 2, "sha1": "bbb"}]
    out = assemble_text("Truck <image> then <image> end", imgs, CAPS)
    assert out == "Truck [Image 1: a circuit with two resistors] then [Image 2: a bar chart] end"


def test_bare_placeholder_without_images_is_left_alone():
    assert assemble_text("See <image> here", [], CAPS) == "See <image> here"
