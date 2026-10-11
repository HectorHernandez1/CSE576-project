"""Build the MM-RQR training set: StackExchange questions with images, paired with their accepted answer.

Source: HuggingFaceH4/stack-exchange-preferences, the same dump TongSearch-QR / RQR trained on (they kept
text-only posts; we keep the posts with images). One parquet directory per site, raw HTML, each answer with a
`selected` flag (accepted by the asker) and `pm_score` (log2(1 + upvotes), +1 if accepted).

A training example is (question text with `<image N>` placeholders + the image files, accepted answer text).
Records use the MRMR record layout, so `text_assembly`, `rewrite.prompted_vlm.build_content` and the captioner
work on them unchanged:

    data/stackexchange/<site>.jsonl        one record per kept question (resumable per site, `.done` marker)
    data/stackexchange/images/<sha1>.<ext> deduplicated by content hash, downscaled to max_image_side
    data/stackexchange/{train,dev}.jsonl   merged, capped per site, split by a hash of the question id

    {"id": "academia-110774", "site": "academia.stackexchange.com", "qid": 110774, "url": ..., "date": ...,
     "text": <question body; the dump has no titles>, "images": [{"n", "path", "sha1", "width", "height", "url"}],
     "answer": {"id", "text", "pm_score"}, "split": "train" | "dev"}

Leakage guards: questions that are MM-BRIGHT queries (same site and post id) are dropped; MRMR's queries come from
MMMU-Pro, not StackExchange, so nothing else is needed for MRMR.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Iterator

from ..common.mrmr_data import iter_rows, list_shards, open_remote_parquet, read_jsonl, save_image, shard_url

log = logging.getLogger(__name__)

SE_ORG, SE_NAME = "HuggingFaceH4", "stack-exchange-preferences"
MMBRIGHT_ORG, MMBRIGHT_NAME = "mm-bright", "MM-BRIGHT"
USER_AGENT = "mmrqr (CSE 576 course project; training data build)"
# i.stack.imgur.com moved to i.sstatic.net in 2024; the old host still 302s there, but skip the hop.
IMAGE_HOST_REWRITES = {"i.stack.imgur.com": "i.sstatic.net"}

BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "tr", "table", "hr"}
SKIP_TAGS = {"script", "style"}


# --------------------------------------------------------------------------- HTML -> text with image placeholders


class _TextExtractor(HTMLParser):
    """Plain text from StackExchange post HTML; each <img> becomes `<image N>` and its src is recorded."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.image_urls: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self._skip += 1
            return
        if tag == "img":
            src = dict(attrs).get("src") or ""
            if src.startswith(("http://", "https://", "//")):
                self.image_urls.append("https:" + src if src.startswith("//") else src)
                self.parts.append(f" <image {len(self.image_urls)}> ")
            return
        if tag == "br":
            self.parts.append("\n")
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> tuple[str, list[str]]:
    """(text, image urls). Whitespace is collapsed per line; paragraph breaks are kept as blank lines."""
    parser = _TextExtractor()
    parser.feed(raw or "")
    parser.close()
    text = "".join(parser.parts)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text, parser.image_urls


def answer_text(raw: str) -> str:
    """Accepted-answer text for the reward: images are dropped (the reward embedder is text-only)."""
    text, _ = html_to_text(raw)
    return re.sub(r"\s*<image \d+>\s*", " ", text).strip()


# --------------------------------------------------------------------------- selection


@dataclass
class Filters:
    min_images: int = 1
    max_images: int = 4
    min_question_chars: int = 50
    max_question_chars: int = 4000
    min_answer_chars: int = 50
    max_answer_chars: int = 6000
    min_answer_pm_score: int = 1  # pm_score = log2(1 + upvotes) (+1 if accepted); 1 = accepted, not downvoted
    max_aspect_ratio: float | None = 50.0  # Qwen2-VL's processor rejects images over 200:1; these are color strips


def extreme_aspect(img: dict, max_ratio: float | None) -> bool:
    """True when the saved image (record with width/height) is too elongated for the VLM processors."""
    if not max_ratio:
        return False
    w, h = img.get("width") or 0, img.get("height") or 0
    return min(w, h) <= 0 or max(w, h) / min(w, h) > max_ratio


@dataclass
class SiteStats:
    rows: int = 0
    with_image: int = 0
    with_accepted: int = 0
    candidates: int = 0  # passed the text filters
    excluded_mmbright: int = 0
    image_failed: int = 0
    throttled: int = 0  # images still rate-limited (HTTP 429) after the retries; the site is not marked done
    kept: int = 0
    images: int = 0


def site_slug(site: str) -> str:
    """'academia.stackexchange.com' -> 'academia'; 'askubuntu.com' -> 'askubuntu'."""
    return site.split(".")[0].lower()


def question_url(row: dict, site: str) -> str:
    meta = row.get("metadata") or []
    for m in meta:
        if "/questions/" in m:
            return m
    return f"https://{site}/questions/{row['qid']}"


def select_pair(row: dict, site: str, filters: Filters) -> dict | None:
    """The training record for one dataset row, or None if the row does not qualify.

    Images are not downloaded here: the record carries their urls in `images[*].url` and `path`/`sha1` are
    filled in by `materialize_images`.
    """
    accepted = [a for a in row.get("answers") or [] if a.get("selected")]
    if not accepted:
        return None
    ans = max(accepted, key=lambda a: a.get("pm_score", 0))
    if ans.get("pm_score", 0) < filters.min_answer_pm_score:
        return None
    body, urls = html_to_text(row.get("question") or "")
    if not (filters.min_images <= len(urls) <= filters.max_images):
        return None
    if not (filters.min_question_chars <= len(body) <= filters.max_question_chars):
        return None
    a_text = answer_text(ans.get("text") or "")
    if not (filters.min_answer_chars <= len(a_text) <= filters.max_answer_chars):
        return None
    qid = int(row["qid"])
    return {
        "id": f"{site_slug(site)}-{qid}",
        "site": site,
        "qid": qid,
        "url": question_url(row, site),
        "date": row.get("date"),
        "text": body,
        "images": [{"n": n, "url": u} for n, u in enumerate(urls, start=1)],
        "answer": {"id": int(ans["answer_id"]), "text": a_text, "pm_score": int(ans.get("pm_score", 0))},
    }


# --------------------------------------------------------------------------- images


def rewrite_image_url(url: str) -> str:
    for old, new in IMAGE_HOST_REWRITES.items():
        url = url.replace(f"://{old}/", f"://{new}/")
    return url


class Throttle:
    """Request pacing shared by all download workers: at most `rate` requests per second in total, plus a shared
    pause after an HTTP 429. i.sstatic.net sits behind Cloudflare and answers a burst (16 parallel workers) with a
    429 challenge page for every request for a minute or two; about 8 requests/s sustained passes (Oct 10, 2026).
    """

    def __init__(self, rate: float | None):
        self.min_gap = 1.0 / rate if rate else 0.0
        self._lock = threading.Lock()
        self._next = 0.0
        self._paused_until = 0.0

    def wait(self) -> None:
        with self._lock:
            t = max(time.monotonic(), self._next, self._paused_until)
            self._next = t + self.min_gap
        delay = t - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def pause(self, seconds: float) -> None:
        """Hold every worker for `seconds` (the longest pending pause wins)."""
        with self._lock:
            self._paused_until = max(self._paused_until, time.monotonic() + seconds)


class RateLimited(Exception):
    """The host kept answering 429 after the retries; the record is skipped and the site left unfinished."""


def fetch_bytes(
    url: str,
    timeout: float = 20.0,
    max_bytes: int = 20 * 1024 * 1024,
    throttle: Throttle | None = None,
    retries: int = 3,
    backoff: float = 60.0,
) -> bytes | None:
    """The image bytes, or None when the url is dead or not an image. A 429 is not a dead image: the fetch waits
    `backoff` seconds (doubling each time, shared with the other workers through `throttle`) and retries, and
    raises RateLimited after `retries` failed retries."""
    req = urllib.request.Request(rewrite_image_url(url), headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        if throttle is not None:
            throttle.wait()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ctype = r.headers.get("Content-Type", "")
                if not ctype.startswith("image/"):
                    return None
                data = r.read(max_bytes + 1)
                return None if len(data) > max_bytes else data
        except urllib.error.HTTPError as e:
            if e.code != 429:
                return None
            hold = backoff * 2**attempt
            log.warning("429 from %s; pausing downloads %.0f s (retry %d/%d)", req.full_url.split("/")[2], hold, attempt + 1, retries)
            if throttle is not None:
                throttle.pause(hold)
            else:
                time.sleep(hold)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None
    raise RateLimited(url)


def materialize_images(rec: dict, images_dir: Path, max_side: int | None, throttle: Throttle | None = None,
                       max_aspect_ratio: float | None = None) -> bool:
    """Download the record's images into images_dir. False (and the record untouched) if any image is dead or
    too elongated for the VLM; RateLimited if the host is still throttling after the retries."""
    done = []
    for img in rec["images"]:
        data = fetch_bytes(img["url"], throttle=throttle)
        if data is None:
            return False
        try:
            saved = save_image(data, images_dir, max_side)
        except Exception as e:  # unreadable image
            log.debug("%s image %d unreadable: %s", rec["id"], img["n"], e)
            return False
        if extreme_aspect(saved, max_aspect_ratio):
            log.debug("%s image %d is %dx%d, too elongated", rec["id"], img["n"], saved["width"], saved["height"])
            return False
        done.append({"n": img["n"], **saved, "url": img["url"]})
    rec["images"] = done
    return True


# --------------------------------------------------------------------------- MM-BRIGHT exclusion


def mmbright_domain_site(domain: str, overrides: dict[str, str]) -> str:
    return overrides.get(domain, f"{domain}.stackexchange.com")


def load_mmbright_ids(domains: Iterable[str], overrides: dict[str, str]) -> set[tuple[str, int]]:
    """{(site, post id)} of every MM-BRIGHT query. Ids are '<post id>_<n>' in examples/<domain>.parquet."""
    out: set[tuple[str, int]] = set()
    for domain in domains:
        site = mmbright_domain_site(domain, overrides)
        url = shard_url(MMBRIGHT_ORG, MMBRIGHT_NAME, f"examples/{domain}.parquet")
        f, pf = open_remote_parquet(url)
        try:
            n = 0
            for row in iter_rows(pf, ["id"]):
                out.add((site, int(str(row["id"]).split("_")[0])))
                n += 1
        finally:
            f.close()
        log.info("MM-BRIGHT %s -> %s: %d query ids", domain, site, n)
    return out


# --------------------------------------------------------------------------- per-site build


def list_sites() -> list[str]:
    """Every site directory in the dataset ('data/<site>/...parquet')."""
    shards = list_shards(SE_ORG, SE_NAME, "data")
    return sorted({s.split("/")[1] for s in shards})


def is_meta_site(site: str) -> bool:
    """'academia.meta.stackexchange.com', 'meta.stackoverflow.com', 'meta.stackexchange.com' are per-site meta boards."""
    return ".meta." in site or site.startswith("meta.")


def site_shards(site: str) -> list[str]:
    return list_shards(SE_ORG, SE_NAME, f"data/{site}")


def iter_site_rows(site: str, limit: int | None = None) -> Iterator[dict]:
    n = 0
    for shard in site_shards(site):
        f, pf = open_remote_parquet(shard_url(SE_ORG, SE_NAME, shard))
        try:
            for row in iter_rows(pf, ["qid", "question", "answers", "date", "metadata"]):
                yield row
                n += 1
                if limit is not None and n >= limit:
                    return
        finally:
            f.close()


def build_site(
    site: str,
    out_dir: Path,
    filters: Filters,
    exclude: set[tuple[str, int]],
    max_image_side: int | None = 1024,
    limit: int | None = None,
    workers: int = 4,
    rate: float | None = 8.0,
    max_records: int | None = None,
    seed: int = 0,
) -> SiteStats:
    """Write out_dir/<site>.jsonl with qualifying questions whose images all downloaded.

    Without `max_records` every qualifying question is kept, images downloaded as the dump is scanned. With it
    the site is scanned first (text only, no downloads), the candidates are shuffled with a seed, and images are
    fetched in that order until `max_records` questions are kept, so a big site costs only the images it
    contributes to the training set (the merge caps at the same number).

    Resumable: records already in the file are kept and their qids skipped; a `.done` marker means the
    site is complete (unless `limit` is set, which never writes the marker, or some records were still
    rate-limited after the retries: a rerun then retries just those).
    """
    import random

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{site}.jsonl"
    marker = out_dir / f"{site}.jsonl.done"
    stats = SiteStats()
    have: dict[int, int] = {}  # qid -> number of images, for the records already in the file
    if target.exists():
        have = {r["qid"]: len(r["images"]) for r in read_jsonl(target)}
        stats.kept = len(have)
        stats.images = sum(have.values())
    if marker.exists() and limit is None:
        log.info("%s: already done (%d records), skipping", site, stats.kept)
        return stats
    if max_records is not None and stats.kept >= max_records and limit is None:
        log.info("%s: already has %d records (cap %d), marking done", site, stats.kept, max_records)
        marker.touch()
        return stats
    stats.kept = stats.images = 0  # recounted below as the scan passes the records we already have
    images_dir = out_dir / "images"
    throttle = Throttle(rate)

    def materialize(rec: dict) -> str:
        try:
            return "kept" if materialize_images(rec, images_dir, max_image_side, throttle, filters.max_aspect_ratio) else "dead"
        except RateLimited:
            return "throttled"

    def consider(row: dict) -> dict | None:
        stats.rows += 1
        if int(row["qid"]) in have:
            stats.kept += 1
            stats.images += have[int(row["qid"])]
            return None
        rec = select_pair(row, site, filters)
        if rec is None:
            return None
        stats.candidates += 1
        if (site, rec["qid"]) in exclude:
            stats.excluded_mmbright += 1
            return None
        return rec

    def progress() -> None:
        log.info("%s: %d rows, %d candidates, %d kept, %d image failures", site, stats.rows, stats.candidates,
                 stats.kept, stats.image_failed)

    batch = 4 * workers
    with open(target, "a") as out, ThreadPoolExecutor(max_workers=workers) as pool:

        def fetch(recs: list[dict]) -> None:
            for rec, status in zip(recs, pool.map(materialize, recs)):
                if status == "kept":
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats.kept += 1
                    stats.images += len(rec["images"])
                elif status == "throttled":
                    stats.throttled += 1
                else:
                    stats.image_failed += 1
            out.flush()

        if max_records is None:
            pending: list[dict] = []
            for row in iter_site_rows(site, limit):
                rec = consider(row)
                if rec is not None:
                    pending.append(rec)
                if len(pending) >= batch:
                    fetch(pending)
                    pending = []
                    if stats.rows % 2000 < batch:
                        progress()
            fetch(pending)
        else:
            candidates = [rec for row in iter_site_rows(site, limit) if (rec := consider(row)) is not None]
            random.Random(f"{seed}:{site}").shuffle(candidates)
            log.info("%s: %d rows -> %d candidates, %d already kept; fetching images until %d kept",
                     site, stats.rows, stats.candidates, stats.kept, max_records)
            cursor = 0
            while cursor < len(candidates) and stats.kept < max_records:
                chunk = candidates[cursor:cursor + min(batch, max_records - stats.kept)]
                cursor += len(chunk)
                fetch(chunk)
                if cursor % (10 * batch) < batch:
                    progress()
    if stats.throttled:
        log.warning("%s: %d questions skipped while rate-limited; not marking the site done, rerun to retry them",
                    site, stats.throttled)
    elif limit is None:
        marker.touch()
    log.info("%s: %d rows -> %d candidates, %d MM-BRIGHT excluded, %d image failures, %d throttled, %d kept (%d images)",
             site, stats.rows, stats.candidates, stats.excluded_mmbright, stats.image_failed, stats.throttled, stats.kept, stats.images)
    return stats


# --------------------------------------------------------------------------- merge + split


def split_of(record_id: str, dev_fraction: float, seed: str = "mmrqr") -> str:
    """Deterministic train/dev assignment from the record id, independent of site order or caps."""
    h = int(hashlib.sha1(f"{seed}:{record_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < dev_fraction else "train"


@dataclass
class MergeStats:
    per_site: dict[str, int] = field(default_factory=dict)
    train: int = 0
    dev: int = 0
    dropped: int = 0  # records with an image too elongated for the VLM (built before the filter existed)


def merge_sites(
    out_dir: Path,
    sites: Iterable[str],
    max_per_site: int | None,
    dev_fraction: float,
    seed: int = 0,
    max_aspect_ratio: float | None = None,
) -> MergeStats:
    """Concatenate the per-site files into train.jsonl / dev.jsonl, taking at most max_per_site questions per
    site (chosen by a seeded shuffle of the site's records, so reruns pick the same ones). Records with an
    image over max_aspect_ratio are dropped first."""
    import random

    stats = MergeStats()
    with open(out_dir / "train.jsonl.tmp", "w") as tr, open(out_dir / "dev.jsonl.tmp", "w") as dv:
        for site in sites:
            path = out_dir / f"{site}.jsonl"
            if not path.exists():
                log.warning("%s: no file, skipping", site)
                continue
            recs = read_jsonl(path)
            usable = [r for r in recs if not any(extreme_aspect(i, max_aspect_ratio) for i in r["images"])]
            stats.dropped += len(recs) - len(usable)
            recs = usable
            if max_per_site is not None and len(recs) > max_per_site:
                random.Random(f"{seed}:{site}").shuffle(recs)
                recs = sorted(recs[:max_per_site], key=lambda r: r["qid"])
            stats.per_site[site] = len(recs)
            for rec in recs:
                rec["split"] = split_of(rec["id"], dev_fraction)
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                if rec["split"] == "dev":
                    dv.write(line)
                    stats.dev += 1
                else:
                    tr.write(line)
                    stats.train += 1
    (out_dir / "train.jsonl.tmp").replace(out_dir / "train.jsonl")
    (out_dir / "dev.jsonl.tmp").replace(out_dir / "dev.jsonl")
    return stats
