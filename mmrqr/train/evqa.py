"""Build the E-VQA training set: image + question paired with the Wikipedia section that answers it.

Source: Encyclopedic-VQA (Mensink et al., ICCV 2023) as packaged in M2KR (PreFLMR, Lin et al., ACL 2024):
`EVQA_data/{train,valid}` (question, image path, gold passage id and text) and `EVQA_passages/{split}_passages`
(the split's passage corpus, ~50k Wikipedia sections). Images live in a separate repo as two archives,
iNaturalist (`inat.zip`) and Google Landmarks v2 (`google-landmark.tar`).

Why this set (review/suggestion.md): run 15 showed the StackExchange targets (accepted answers) teach the policy to
commit to a short answer; E-VQA's positives are encyclopedia sections from a real corpus. The gold section goes in
the record's `answer`, so the GRPO loader and reward run unchanged on this directory.

Records use the MRMR layout like the StackExchange set; the question has one image, placed before the text:

    {"id": "evqa-EVQA_0", "source": "evqa", "split": "train", "text": "<image 1> Is this plant poisonous?",
     "images": [{"n": 1, "path", "sha1", "width", "height", "img_path"}],
     "answer": {"id": "WikiWeb_Heracleum mantegazzianum_0", "text": <the section>},
     "gold_answer": "yes", "question_type": "templated"}

Two steps, both resumable (`scripts/train/03_build_evqa.py`):
    pool    a seeded pool of candidate questions (one per image) with their images fetched:
            data/evqa/pool_{train,dev}.jsonl, data/evqa/images/, data/evqa/image_index.jsonl
    sample  after the pool is captioned: rank each candidate's gold section under the reward embedder and sample
            train.jsonl by rank bins (WikiSeeker's hit-rank sampling); dev.jsonl is a uniform draw of the dev pool.
"""

from __future__ import annotations

import io
import json
import logging
import random
import struct
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from ..common.mrmr_data import HF_RESOLVE, iter_rows, list_shards, open_remote_parquet, read_jsonl, save_image

log = logging.getLogger(__name__)

USER_AGENT = "mmrqr (CSE 576 course project; training data build)"
SPLIT_FILES = {"train": "train", "dev": "valid"}  # our split -> M2KR split
QUESTION_COLUMNS = ["question_id", "question", "img_path", "pos_item_ids", "pos_item_contents", "gold_answer", "question_type"]


# --------------------------------------------------------------------------- questions and passages


def _repo(repo: str) -> tuple[str, str]:
    org, name = repo.split("/", 1)
    return org, name


def read_m2kr(repo: str, config: str, split: str, columns: list[str]) -> list[dict]:
    """Every row of one M2KR config/split (e.g. EVQA_data/train), reading only `columns`."""
    org, name = _repo(repo)
    rows: list[dict] = []
    for shard in list_shards(org, name, config):
        if not shard.split("/")[1].startswith(f"{split}-"):
            continue
        f, pf = open_remote_parquet(HF_RESOLVE.format(org=org, subset=name, path=shard))
        try:
            rows.extend(iter_rows(pf, columns))
        finally:
            f.close()
    if not rows:
        raise RuntimeError(f"no rows for {repo} {config}/{split}")
    return rows


def load_questions(repo: str, split: str) -> list[dict]:
    """E-VQA questions of our split ('train' or 'dev', the latter from M2KR's valid split)."""
    return read_m2kr(repo, "EVQA_data", SPLIT_FILES[split], QUESTION_COLUMNS)


def load_passages(repo: str, split: str) -> tuple[list[str], list[str]]:
    """(passage ids, passage texts) of the corpus our split's gold sections are drawn from."""
    rows = read_m2kr(repo, "EVQA_passages", f"{SPLIT_FILES[split]}_passages", ["passage_id", "passage_content"])
    return [r["passage_id"] for r in rows], [r["passage_content"] for r in rows]


def pick_pool(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A seeded sample of n questions, at most one per image (many E-VQA images carry several questions), so the
    pool spreads over images and entities. Returned in question order so reruns write identical files."""
    by_image: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: r["question_id"]):
        by_image.setdefault(row["img_path"], row)
    unique = list(by_image.values())
    random.Random(seed).shuffle(unique)
    return sorted(unique[:n], key=lambda r: r["question_id"])


def make_record(row: Mapping, split: str) -> dict:
    """The training record of one E-VQA question; `images` holds only `img_path` until the image is fetched."""
    if len(row["pos_item_ids"]) != 1:
        raise ValueError(f"{row['question_id']}: expected one gold passage, got {len(row['pos_item_ids'])}")
    return {
        "id": f"evqa-{row['question_id']}",
        "source": "evqa",
        "split": split,
        "text": f"<image 1> {row['question'].strip()}",
        "images": [{"n": 1, "img_path": row["img_path"]}],
        "answer": {"id": row["pos_item_ids"][0], "text": row["pos_item_contents"][0]},
        "gold_answer": row.get("gold_answer"),
        "question_type": row.get("question_type"),
    }


# --------------------------------------------------------------------------- images


def archive_member(img_path: str, archives: Mapping[str, Mapping]) -> tuple[str, str]:
    """(archive key, member name) of an M2KR img_path: 'inat/train/x/y.jpg' -> ('inat', 'train/x/y.jpg')."""
    key, rest = img_path.split("/", 1)
    if key not in archives:
        raise KeyError(f"no archive configured for {img_path!r}; known: {sorted(archives)}")
    return key, f"{archives[key].get('member_prefix', '')}{rest}"


class RemoteFile(io.RawIOBase):
    """A seekable read-only view of a Hugging Face file through HTTP range requests.

    The resolve URL redirects to a signed CDN URL that expires; a 403 or 410 re-resolves it and retries.
    """

    def __init__(self, url: str, timeout: float = 60.0, retries: int = 3):
        self.url, self.timeout, self.retries = url, timeout, retries
        self.pos = 0
        self._lock = threading.Lock()
        self._resolve()

    def _resolve(self) -> None:
        req = urllib.request.Request(self.url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.size = int(r.headers["Content-Length"])
            self.final_url = r.url

    def read_range(self, start: int, length: int) -> bytes:
        """`length` bytes from `start` (thread-safe: does not move the file position)."""
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.final_url, headers={
                "User-Agent": USER_AGENT, "Range": f"bytes={start}-{start + length - 1}"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = r.read()
                if len(data) != length:
                    raise OSError(f"short read: {len(data)} of {length} bytes at {start}")
                return data
            except urllib.error.HTTPError as e:
                if e.code not in (403, 410, 429) and e.code < 500 or attempt == self.retries:
                    raise
                if e.code in (403, 410):
                    with self._lock:
                        self._resolve()  # the signed URL expired
                else:
                    time.sleep(5 * 2**attempt)  # the CDN is busy (429) or timed out (502/503/504): back off, retry
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt == self.retries:
                    raise
                time.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")

    # io.RawIOBase, so zipfile can read the central directory through it
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self.read_range(self.pos, n)
        b[:n] = data
        self.pos += n
        return n


class RemoteZip:
    """Single members of a remote zip: the central directory is read once, then each member costs one range
    request (local header + compressed data), so 20k images out of the 8.9 GB iNaturalist zip move ~3 GB."""

    LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")  # 30 bytes; the last two are the name and extra-field lengths

    def __init__(self, url: str):
        self.file = RemoteFile(url)
        with zipfile.ZipFile(io.BufferedReader(self.file, buffer_size=1 << 20)) as z:
            self.members = {i.filename: i for i in z.infolist() if not i.is_dir()}
        log.info("%s: %d members", url.rsplit("/", 1)[-1], len(self.members))

    def read(self, name: str) -> bytes:
        info = self.members[name]
        # The local extra field can differ from the central one; 1 KiB of slack covers it in the same request.
        span = self.LOCAL_HEADER.size + len(info.filename.encode()) + 1024 + info.compress_size
        span = min(span, self.file.size - info.header_offset)
        blob = self.file.read_range(info.header_offset, span)
        sig, *_, name_len, extra_len = self.LOCAL_HEADER.unpack_from(blob)
        if sig != b"PK\x03\x04":
            raise OSError(f"{name}: bad local header")
        start = self.LOCAL_HEADER.size + name_len + extra_len
        if start + info.compress_size > len(blob):
            blob += self.file.read_range(info.header_offset + len(blob), start + info.compress_size - len(blob))
        data = blob[start:start + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            return data
        if info.compress_type == zipfile.ZIP_DEFLATED:
            return zlib.decompress(data, -15)
        raise OSError(f"{name}: unsupported compression {info.compress_type}")


class _Progress(io.RawIOBase):
    """A read-through wrapper that logs every `every` bytes, so a long silent stream shows it is moving."""

    def __init__(self, raw, label: str, every: int = 256 << 20):
        self.raw, self.label, self.every = raw, label, every
        self.n, self.next, self.t0 = 0, every, time.time()

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        data = self.raw.read(len(b))
        b[:len(data)] = data
        self.n += len(data)
        if self.n >= self.next:
            self.next += self.every
            log.info("%s: %.1f GB streamed, %.0f MB/s", self.label, self.n / 1e9, self.n / 1e6 / max(time.time() - self.t0, 1e-9))
        return len(data)


def iter_tar_members(url: str, wanted: set[str]) -> Iterable[tuple[str, bytes]]:
    """(name, bytes) of the wanted members of a remote tar, streamed once (a tar has no index); stops early when
    every wanted member was seen."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    left = set(wanted)
    with urllib.request.urlopen(req, timeout=120) as r:
        stream = io.BufferedReader(_Progress(r, url.rsplit("/", 1)[-1]), buffer_size=1 << 20)
        tf = tarfile.open(fileobj=stream, mode="r|")
        for m in tf:
            if m.isfile() and m.name in left:
                f = tf.extractfile(m)
                if f is not None:
                    yield m.name, f.read()
                    left.discard(m.name)
                    if not left:
                        return


@dataclass
class FetchStats:
    wanted: int = 0
    cached: int = 0
    fetched: int = 0
    failed: int = 0


def load_image_index(path: Path) -> dict[str, dict]:
    """img_path -> saved image record, from the append-only index the fetch writes as it goes."""
    return {r["img_path"]: r for r in read_jsonl(path)} if path.exists() else {}


def fetch_images(
    img_paths: Iterable[str],
    out_dir: Path,
    images_repo: str,
    archives: Mapping[str, Mapping],
    max_side: int | None = 1024,
    workers: int = 8,
) -> FetchStats:
    """Fetch every img_path not yet in out_dir/image_index.jsonl into out_dir/images/ (by sha1, downscaled)."""
    index_path = out_dir / "image_index.jsonl"
    images_dir = out_dir / "images"
    have = load_image_index(index_path)
    wanted = sorted(set(img_paths))
    stats = FetchStats(wanted=len(wanted), cached=sum(p in have for p in wanted))
    todo: dict[str, dict[str, str]] = {}  # archive key -> member -> img_path
    for p in wanted:
        if p not in have:
            key, member = archive_member(p, archives)
            todo.setdefault(key, {})[member] = p
    org, name = _repo(images_repo)
    lock = threading.Lock()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(index_path, "a") as index:

        def keep(img_path: str, data: bytes | None) -> None:
            saved = None
            if data is not None:
                try:
                    saved = save_image(data, images_dir, max_side)
                except Exception as e:  # unreadable image
                    log.debug("%s unreadable: %s", img_path, e)
            with lock:
                if saved is None:
                    stats.failed += 1
                    return
                index.write(json.dumps({"img_path": img_path, **saved}) + "\n")
                stats.fetched += 1
                if stats.fetched % 1000 == 0:
                    index.flush()
                    log.info("images: %d fetched, %d failed, %d to go", stats.fetched, stats.failed,
                             stats.wanted - stats.cached - stats.fetched - stats.failed)

        for key, members in todo.items():
            url = HF_RESOLVE.format(org=org, subset=name, path=archives[key]["file"])
            log.info("%s: %d images from %s", key, len(members), archives[key]["file"])
            if archives[key]["file"].endswith(".zip"):
                z = RemoteZip(url)

                def one(member: str) -> None:
                    try:
                        data = z.read(member) if member in z.members else None
                    except Exception as e:
                        log.warning("%s: %s", member, e)
                        data = None
                    keep(members[member], data)

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(one, sorted(members)))
            else:
                seen = set()
                for member, data in iter_tar_members(url, set(members)):
                    seen.add(member)
                    keep(members[member], data)
                for member in set(members) - seen:
                    keep(members[member], None)
    return stats


def attach_images(records: list[dict], index: Mapping[str, dict]) -> tuple[list[dict], int]:
    """Records with their image resolved from the index; records whose image is missing are dropped."""
    out, missing = [], 0
    for rec in records:
        img_path = rec["images"][0]["img_path"]
        if img_path not in index:
            missing += 1
            continue
        saved = {k: v for k, v in index[img_path].items() if k != "img_path"}
        out.append({**rec, "images": [{"n": 1, **saved, "img_path": img_path}]})
    return out, missing


# --------------------------------------------------------------------------- hit-rank sampling


def gold_ranks(queries: np.ndarray, passages: np.ndarray, gold: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """1-based rank of each query's gold passage among all passages (ties count in the gold's favour).

    queries (n, d) and passages (m, d) are L2-normalized; gold (n,) holds row indices into passages.
    """
    ranks = np.empty(len(queries), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        scores = queries[s:s + chunk] @ passages.T
        g = scores[np.arange(len(scores)), gold[s:s + chunk]]
        ranks[s:s + chunk] = 1 + (scores > g[:, None]).sum(axis=1)
    return ranks


@dataclass
class BinCount:
    lo: int
    hi: int | None
    wanted: int
    available: int
    taken: int


def rank_bin(rank: int, bins: list[Mapping]) -> int | None:
    for i, b in enumerate(bins):
        if rank >= b["lo"] and (b["hi"] is None or rank <= b["hi"]):
            return i
    return None


def sample_by_rank(records: list[dict], ranks: Mapping[str, int], bins: list[Mapping], seed: int = 0) -> tuple[list[dict], list[BinCount]]:
    """Up to `n` records per rank bin, chosen by a seeded shuffle; a bin with too few candidates gives all it has
    (the shortfall is reported, not filled from other bins, so the mix stays what the config says)."""
    by_bin: list[list[dict]] = [[] for _ in bins]
    for rec in sorted(records, key=lambda r: r["id"]):
        i = rank_bin(ranks[rec["id"]], bins)
        if i is not None:
            by_bin[i].append(rec)
    rng = random.Random(seed)
    out, counts = [], []
    for b, members in zip(bins, by_bin):
        rng.shuffle(members)
        take = members[: b["n"]]
        out.extend(take)
        counts.append(BinCount(b["lo"], b["hi"], b["n"], len(members), len(take)))
    return sorted(out, key=lambda r: r["id"]), counts


def write_jsonl(path: Path, records: Iterable[Mapping]) -> int:
    """Write atomically (tmp + rename), so a crash never leaves a half-written split behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n
