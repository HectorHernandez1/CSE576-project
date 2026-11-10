import io
import json
import tarfile
import zipfile

import numpy as np
import pytest

from mmrqr.common.config import load_config
from mmrqr.train import evqa
from mmrqr.train.evqa import (
    RemoteZip,
    archive_member,
    attach_images,
    gold_ranks,
    iter_tar_members,
    make_record,
    pick_pool,
    rank_bin,
    sample_by_rank,
    write_jsonl,
)
from mmrqr.train.grpo.data import load_examples

ARCHIVES = {"inat": {"file": "EVQA/inat.zip", "member_prefix": ""},
            "google-landmark": {"file": "EVQA/google-landmark.tar", "member_prefix": "./"}}
ROW = {"question_id": "EVQA_0", "question": " Is this plant poisonous? ",
       "img_path": "inat/train/06513_Plantae_Heracleum/68bb.jpg",
       "pos_item_ids": ["WikiWeb_Heracleum mantegazzianum_0"],
       "pos_item_contents": ["Heracleum mantegazzianum, commonly known as giant hogweed, is phototoxic."],
       "gold_answer": "yes", "question_type": "templated"}


def test_make_record_puts_the_gold_section_in_answer():
    rec = make_record(ROW, "train")
    assert rec["id"] == "evqa-EVQA_0" and rec["split"] == "train" and rec["source"] == "evqa"
    assert rec["text"] == "<image 1> Is this plant poisonous?"
    assert rec["images"] == [{"n": 1, "img_path": ROW["img_path"]}]
    assert rec["answer"] == {"id": "WikiWeb_Heracleum mantegazzianum_0", "text": ROW["pos_item_contents"][0]}
    with pytest.raises(ValueError):
        make_record(dict(ROW, pos_item_ids=["a", "b"], pos_item_contents=["x", "y"]), "train")


def test_pick_pool_one_question_per_image_seeded_and_ordered():
    rows = [dict(ROW, question_id=f"EVQA_{i}", img_path=f"inat/train/d/{i // 2}.jpg") for i in range(20)]
    pool = pick_pool(rows, 5, seed=0)
    assert len(pool) == 5 and len({r["img_path"] for r in pool}) == 5
    assert [r["question_id"] for r in pool] == sorted(r["question_id"] for r in pool)
    assert pool == pick_pool(list(reversed(rows)), 5, seed=0)  # input order does not matter
    assert len(pick_pool(rows, 100)) == 10  # never more than one per image


def test_archive_member_maps_img_path_into_each_archive():
    assert archive_member("inat/train/d/x.jpg", ARCHIVES) == ("inat", "train/d/x.jpg")
    assert archive_member("google-landmark/train/f/f/a/ffa9.jpg", ARCHIVES) == ("google-landmark", "./train/f/f/a/ffa9.jpg")
    with pytest.raises(KeyError):
        archive_member("oven/x.jpg", ARCHIVES)


class BytesRemote:
    """RemoteFile over an in-memory blob: same read_range contract, no network."""

    def __init__(self, blob: bytes):
        self.blob, self.size, self.calls = blob, len(blob), 0

    def read_range(self, start, length):
        self.calls += 1
        return self.blob[start:start + length]


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_remote_zip_reads_single_members_with_one_request(method):
    buf = io.BytesIO()
    payloads = {f"train/d{i}/img{i}.jpg": bytes([i]) * (500 + 37 * i) for i in range(5)}
    with zipfile.ZipFile(buf, "w", compression=method) as z:
        z.writestr("train/d0/", b"")
        for name, data in payloads.items():
            z.writestr(name, data)
    blob = buf.getvalue()
    rz = RemoteZip.__new__(RemoteZip)  # skip the HTTP resolve; same central-directory read as __init__
    rz.file = BytesRemote(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        rz.members = {i.filename: i for i in z.infolist() if not i.is_dir()}
    assert set(rz.members) == set(payloads)
    for name, data in payloads.items():
        before = rz.file.calls
        assert rz.read(name) == data
        assert rz.file.calls - before == 1


def test_iter_tar_members_keeps_only_wanted_and_stops_early(monkeypatch):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in ["./train/a.jpg", "./train/b.jpg", "./train/c.jpg"]:
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(evqa.urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(buf.getvalue()))
    got = dict(iter_tar_members("https://x/t.tar", {"./train/a.jpg", "./train/b.jpg"}))
    assert got == {"./train/a.jpg": b"./train/a.jpg", "./train/b.jpg": b"./train/b.jpg"}


def test_gold_ranks_counts_strictly_better_passages():
    passages = np.eye(4, dtype=np.float32)
    queries = np.array([[0.9, 0.1, 0, 0], [0.9, 0.1, 0, 0], [0.5, 0.5, 0, 0]], dtype=np.float32)
    ranks = gold_ranks(queries, passages, np.array([0, 1, 1]), chunk=2)
    assert ranks.tolist() == [1, 2, 1]  # a tie goes to the gold


def test_sample_by_rank_fills_bins_and_reports_shortfall():
    bins = [{"lo": 1, "hi": 5, "n": 2}, {"lo": 6, "hi": 200, "n": 3}, {"lo": 201, "hi": None, "n": 10}]
    recs = [{"id": f"q{i:02d}"} for i in range(12)]
    ranks = {f"q{i:02d}": r for i, r in enumerate([1, 2, 3, 4, 7, 8, 50, 300, 999, 201, 6, 5])}
    chosen, counts = sample_by_rank(recs, ranks, bins, seed=0)
    assert [(c.available, c.taken) for c in counts] == [(5, 2), (4, 3), (3, 3)]
    assert len(chosen) == 8 and [r["id"] for r in chosen] == sorted(r["id"] for r in chosen)
    assert sample_by_rank(list(reversed(recs)), ranks, bins, seed=0)[0] == chosen
    assert rank_bin(5, bins) == 0 and rank_bin(6, bins) == 1 and rank_bin(10**6, bins) == 2


def test_built_records_load_into_grpo_with_the_section_as_answer(tmp_path):
    from PIL import Image

    (tmp_path / "images").mkdir()
    Image.new("RGB", (64, 48)).save(tmp_path / "images" / "s1.jpg")
    index = {ROW["img_path"]: {"img_path": ROW["img_path"], "path": "images/s1.jpg", "sha1": "s1", "width": 64, "height": 48}}
    other = make_record(dict(ROW, question_id="EVQA_1", img_path="inat/train/missing.jpg"), "train")
    recs, missing = attach_images([make_record(ROW, "train"), other], index)
    assert missing == 1 and recs[0]["images"][0]["sha1"] == "s1"
    write_jsonl(tmp_path / "train.jsonl", recs)
    assert not (tmp_path / "train.jsonl.tmp").exists()
    ex = load_examples(tmp_path, "train", {"s1": "a tall white umbel"}, "T")
    assert ex[0]["answer"] == ROW["pos_item_contents"][0]
    assert ex[0]["original_query"] == "[Image 1: a tall white umbel] Is this plant poisonous?"
    assert ex[0]["prompt"][0]["content"][0] == {"type": "image"}


def test_config_bins_are_ordered_and_disjoint():
    cfg = load_config()["evqa_data"]
    bins = cfg["bins"]
    assert bins[0]["lo"] == 1 and bins[-1]["hi"] is None
    for a, b in zip(bins, bins[1:]):
        assert b["lo"] == a["hi"] + 1
    assert set(cfg["archives"]) == {"inat", "google-landmark"}


def test_remote_file_retries_a_gateway_timeout(monkeypatch):
    import urllib.error

    from mmrqr.train.evqa import RemoteFile

    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.get_header("Range"))
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 504, "Gateway Time-out", {}, None)
        return io.BytesIO(b"abcd")

    monkeypatch.setattr(evqa.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(evqa.time, "sleep", lambda s: None)
    rf = RemoteFile.__new__(RemoteFile)  # skip the HEAD resolve
    rf.url = rf.final_url = "https://x/f.zip"
    rf.timeout, rf.retries, rf.size, rf.pos = 1, 3, 100, 0
    rf._lock = evqa.threading.Lock()
    assert rf.read_range(10, 4) == b"abcd"
    assert calls == ["bytes=10-13", "bytes=10-13"]
    monkeypatch.setattr(evqa.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)))
    with pytest.raises(urllib.error.HTTPError):
        rf.read_range(10, 4)  # a 404 is not retried
