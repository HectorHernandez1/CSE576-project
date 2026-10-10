from mmrqr.train.stackexchange import (
    Filters,
    answer_text,
    html_to_text,
    is_meta_site,
    mmbright_domain_site,
    rewrite_image_url,
    select_pair,
    split_of,
)

Q_HTML = (
    '<p>When should I use a <strong>raft</strong>?</p>\n\n'
    '<p>Raft\n<a href="https://i.stack.imgur.com/a.jpg" rel="noreferrer"><img src="https://i.stack.imgur.com/a.jpg" alt="raft"></a></p>\n'
    '<pre><code>x = 1\n  y = 2</code></pre>\n'
    '<p>Brim <img src="//i.sstatic.net/b.png"> and a data uri <img src="data:image/png;base64,AAAA"> &amp; done.</p>'
)


def test_html_to_text_placeholders_and_layout():
    text, urls = html_to_text(Q_HTML)
    assert urls == ["https://i.stack.imgur.com/a.jpg", "https://i.sstatic.net/b.png"]  # data: uri skipped
    assert text == (
        "When should I use a raft?\n\nRaft\n<image 1>\n\nx = 1\ny = 2\n\nBrim <image 2> and a data uri & done."
    )


def test_script_and_style_are_dropped():
    text, urls = html_to_text("<p>a</p><script>bad()</script><style>p{}</style><p>b</p>")
    assert text == "a\n\nb" and urls == []


def test_answer_text_drops_image_placeholders():
    assert answer_text('<p>Use a raft <img src="https://x/y.png"> like this.</p>') == "Use a raft like this."


def test_rewrite_image_url_moves_old_imgur_host():
    assert rewrite_image_url("https://i.stack.imgur.com/a.jpg") == "https://i.sstatic.net/a.jpg"
    assert rewrite_image_url("https://example.com/a.jpg") == "https://example.com/a.jpg"


def _row(question=Q_HTML, answers=None, qid=65):
    if answers is None:
        answers = [
            {"answer_id": 1, "selected": False, "pm_score": 3, "text": "<p>" + "no " * 40 + "</p>"},
            {"answer_id": 2, "selected": True, "pm_score": 2, "text": "<p>" + "yes " * 40 + "</p>"},
        ]
    return {"qid": qid, "question": question, "answers": answers, "date": "2016/01/12",
            "metadata": ["https://3dprinting.stackexchange.com/questions/65", "https://3dprinting.stackexchange.com", "u"]}


def test_select_pair_takes_the_accepted_answer():
    rec = select_pair(_row(), "3dprinting.stackexchange.com", Filters())
    assert rec["id"] == "3dprinting-65" and rec["qid"] == 65
    assert rec["answer"]["id"] == 2 and rec["answer"]["text"].startswith("yes yes")
    assert [i["n"] for i in rec["images"]] == [1, 2]
    assert rec["url"] == "https://3dprinting.stackexchange.com/questions/65"


def test_select_pair_rejects_no_accepted_too_many_images_or_short_text():
    f = Filters()
    no_accept = [{"answer_id": 1, "selected": False, "pm_score": 5, "text": "<p>" + "a " * 40 + "</p>"}]
    assert select_pair(_row(answers=no_accept), "s.stackexchange.com", f) is None
    assert select_pair(_row(question="<p>short</p>"), "s.stackexchange.com", f) is None  # no image, too short
    many = "<p>" + "word " * 20 + "".join(f'<img src="https://h/{i}.png">' for i in range(5)) + "</p>"
    assert select_pair(_row(question=many), "s.stackexchange.com", f) is None
    assert select_pair(_row(question=many), "s.stackexchange.com", Filters(max_images=5)) is not None


def test_select_pair_rejects_low_scored_accepted_answer():
    low = [{"answer_id": 1, "selected": True, "pm_score": 0, "text": "<p>" + "a " * 40 + "</p>"}]
    assert select_pair(_row(answers=low), "s.stackexchange.com", Filters()) is None
    assert select_pair(_row(answers=low), "s.stackexchange.com", Filters(min_answer_pm_score=0)) is not None


def test_split_is_deterministic_and_roughly_proportional():
    ids = [f"site-{i}" for i in range(4000)]
    splits = [split_of(i, 0.05) for i in ids]
    assert splits == [split_of(i, 0.05) for i in ids]
    dev = splits.count("dev")
    assert 120 < dev < 280  # 5% of 4000 = 200
    assert split_of("site-1", 0.0) == "train"


def test_mmbright_domain_mapping():
    assert mmbright_domain_site("physics", {}) == "physics.stackexchange.com"
    assert mmbright_domain_site("askubuntu", {"askubuntu": "askubuntu.com"}) == "askubuntu.com"


def test_meta_sites_are_recognized():
    assert is_meta_site("academia.meta.stackexchange.com")
    assert is_meta_site("meta.stackoverflow.com") and is_meta_site("meta.stackexchange.com")
    assert not is_meta_site("mathoverflow.net") and not is_meta_site("askubuntu.com")
