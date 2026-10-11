import json

import pytest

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


# --------------------------------------------------------------------------- download pacing and 429 handling


class _Resp:
    def __init__(self, data=b"\x89PNG", ctype="image/png"):
        self.headers = {"Content-Type": ctype}
        self._data = data

    def read(self, n=-1):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code):
    import urllib.error

    return urllib.error.HTTPError("https://i.sstatic.net/a.png", code, "x", {}, None)


def test_throttle_paces_requests_and_shares_pauses(monkeypatch):
    import time as _time

    from mmrqr.train.stackexchange import Throttle

    t = Throttle(rate=4.0)
    clock = [100.0]
    slept = []
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_time, "sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))
    t.wait(); t.wait(); t.wait()
    assert slept == pytest.approx([0.25, 0.25])  # the first call is free, the next ones are 1/rate apart
    t.pause(30.0)
    t.wait()
    assert slept[-1] == pytest.approx(30.0)
    assert Throttle(None).min_gap == 0.0


def test_fetch_bytes_retries_429_and_gives_up(monkeypatch):
    import urllib.request

    from mmrqr.train import stackexchange as se

    calls = []
    answers = [_http_error(429), _http_error(429), _Resp()]
    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    pauses = []
    throttle = se.Throttle(None)
    monkeypatch.setattr(throttle, "pause", lambda s: pauses.append(s))
    assert se.fetch_bytes("https://i.stack.imgur.com/a.png", throttle=throttle, backoff=10.0) == b"\x89PNG"
    assert pauses == [10.0, 20.0] and len(calls) == 3 and calls[0] == "https://i.sstatic.net/a.png"

    answers[:] = [_http_error(429)] * 3
    with pytest.raises(se.RateLimited):
        se.fetch_bytes("https://x/a.png", throttle=throttle, retries=2, backoff=1.0)
    answers[:] = [_http_error(404)]
    assert se.fetch_bytes("https://x/a.png", throttle=throttle) is None  # dead, no retry
    assert not answers


def test_build_site_leaves_rate_limited_site_unfinished(monkeypatch, tmp_path):
    from mmrqr.train import stackexchange as se

    rows = [_row(qid=1), _row(qid=2), _row(qid=3)]
    monkeypatch.setattr(se, "iter_site_rows", lambda site, limit=None: iter(rows))
    outcomes = {1: "ok", 2: "dead", 3: "429"}

    def fake_materialize(rec, images_dir, max_side, throttle=None, max_aspect_ratio=None):
        o = outcomes[rec["qid"]]
        if o == "429":
            raise se.RateLimited("x")
        if o == "ok":
            rec["images"] = [{"n": i["n"], "path": "images/a.png", "sha1": "aaa", "url": i["url"]} for i in rec["images"]]
        return o == "ok"
    monkeypatch.setattr(se, "materialize_images", fake_materialize)
    site = "3dprinting.stackexchange.com"
    s = se.build_site(site, tmp_path, Filters(), set(), workers=2)
    assert (s.kept, s.image_failed, s.throttled) == (1, 1, 1)
    assert not (tmp_path / f"{site}.jsonl.done").exists()
    # rerun: the kept record is skipped, the dead and throttled ones are retried; nothing throttled -> done
    outcomes[3] = "ok"
    s = se.build_site(site, tmp_path, Filters(), set(), workers=2)
    assert (s.kept, s.image_failed, s.throttled) == (2, 1, 0)
    assert (tmp_path / f"{site}.jsonl.done").exists()
    assert [json.loads(l)["qid"] for l in open(tmp_path / f"{site}.jsonl")] == [1, 3]


def test_build_site_samples_a_capped_site_before_downloading(monkeypatch, tmp_path):
    from mmrqr.train import stackexchange as se

    rows = [_row(qid=q) for q in range(1, 11)]
    scans = []
    monkeypatch.setattr(se, "iter_site_rows", lambda site, limit=None: scans.append(site) or iter(rows))
    fetched = []

    def fake_materialize(rec, images_dir, max_side, throttle=None, max_aspect_ratio=None):
        fetched.append(rec["qid"])
        if rec["qid"] == 7:
            return False
        rec["images"] = [{"n": i["n"], "path": "images/a.png", "sha1": "aaa", "url": i["url"]} for i in rec["images"]]
        return True
    monkeypatch.setattr(se, "materialize_images", fake_materialize)
    site = "3dprinting.stackexchange.com"
    s = se.build_site(site, tmp_path, Filters(), set(), workers=2, max_records=3)
    assert (s.rows, s.candidates, s.kept) == (10, 10, 3)
    assert len(fetched) == 3 + (1 if 7 in fetched else 0)  # only the sample is downloaded, not the site
    assert (tmp_path / f"{site}.jsonl.done").exists()
    kept = [json.loads(l)["qid"] for l in open(tmp_path / f"{site}.jsonl")]
    assert len(kept) == 3 and kept != [1, 2, 3]  # a seeded shuffle, not the first rows of the dump
    # the same seed picks the same sample on a fresh run
    s2 = se.build_site(site, tmp_path / "again", Filters(), set(), workers=2, max_records=3)
    assert [json.loads(l)["qid"] for l in open(tmp_path / "again" / f"{site}.jsonl")] == kept
    # a file that already holds the cap is marked done without scanning the dump again
    (tmp_path / f"{site}.jsonl.done").unlink()
    n_scans = len(scans)
    s3 = se.build_site(site, tmp_path, Filters(), set(), workers=2, max_records=3)
    assert (s3.kept, len(scans)) == (3, n_scans)
    assert (tmp_path / f"{site}.jsonl.done").exists()


def test_elongated_images_are_rejected_at_download_and_at_merge(monkeypatch, tmp_path):
    from mmrqr.train import stackexchange as se

    assert se.extreme_aspect({"width": 1024, "height": 8}, 50) and not se.extreme_aspect({"width": 1024, "height": 8}, None)
    assert not se.extreme_aspect({"width": 1024, "height": 768}, 50)
    monkeypatch.setattr(se, "fetch_bytes", lambda url, throttle=None: b"x")
    saved = {"path": "images/a.png", "sha1": "a", "width": 256, "height": 1}
    monkeypatch.setattr(se, "save_image", lambda data, d, side: dict(saved))
    rec = {"id": "x-1", "images": [{"n": 1, "url": "https://i/a.png"}]}
    assert se.materialize_images(dict(rec), tmp_path, 1024, max_aspect_ratio=50) is False
    assert se.materialize_images(dict(rec), tmp_path, 1024) is True
    site = "3dprinting.stackexchange.com"
    good = {"id": "x-2", "qid": 2, "text": "t", "images": [{"n": 1, "path": "images/b.png", "sha1": "b", "width": 640, "height": 480}]}
    bad = {"id": "x-3", "qid": 3, "text": "t", "images": [dict(saved, n=1)]}
    (tmp_path / f"{site}.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    m = se.merge_sites(tmp_path, [site], None, 0.0, max_aspect_ratio=50)
    assert (m.train, m.dev, m.dropped, m.per_site[site]) == (1, 0, 1, 1)
