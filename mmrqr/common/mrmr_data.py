"""Read the MRMR benchmark from Hugging Face with remote column projection and write a lean local copy.

Why remote projection: each corpus shard carries a `vision` column (a full-page screenshot per document,
about a quarter of the bytes) that only screenshot-based retrievers need. Parquet is columnar, so reading
the other columns through HTTP range requests never transfers those bytes.

Local layout, per subset:
    data/mrmr/<subset>/corpus.jsonl    {"id", "modality", "text", "images": [{"n", "path", "sha1", "width", "height"}]}
    data/mrmr/<subset>/queries.jsonl   same fields plus "category", "question", "options", "answer"
    data/mrmr/<subset>/qrels.tsv       query-id  corpus-id  score
    data/mrmr/<subset>/images/<sha1>.<ext>   deduplicated by content hash, downscaled to max_image_side

`<image N>` placeholders in the text refer to image number N (1-based) in the record's `images` list.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import fsspec
import pyarrow.parquet as pq
from PIL import Image

log = logging.getLogger(__name__)

HF_API = "https://huggingface.co/api/datasets/{org}/{subset}"
HF_RESOLVE = "https://huggingface.co/datasets/{org}/{subset}/resolve/main/{path}"
CONFIGS = ("corpus", "query", "qrels")
IMAGE_COL_RE = re.compile(r"^image(?: (\d+))?$")
SKIP_COLUMNS = ("vision",)
EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp"}


# --------------------------------------------------------------------------- remote parquet access


def list_shards(org: str, subset: str, config: str) -> list[str]:
    """Parquet files of one config (e.g. 'corpus/test-00000-of-00053.parquet'), sorted."""
    url = HF_API.format(org=org, subset=subset)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mmrqr"}), timeout=60) as r:
        info = json.loads(r.read())
    files = [s["rfilename"] for s in info.get("siblings", [])]
    shards = sorted(f for f in files if f.startswith(f"{config}/") and f.endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"no parquet shards for {org}/{subset} config={config}; files={files}")
    return shards


def shard_url(org: str, subset: str, path: str) -> str:
    return HF_RESOLVE.format(org=org, subset=subset, path=path)


@dataclass
class ShardStats:
    file_bytes: int = 0
    read_bytes: int = 0  # compressed bytes of the column chunks we actually read


def open_remote_parquet(url: str, block_size: int = 8 * 1024 * 1024):
    fs = fsspec.filesystem("https")
    f = fs.open(url, "rb", block_size=block_size, cache_type="readahead")
    return f, pq.ParquetFile(f)


def projected_columns(pf: pq.ParquetFile) -> list[str]:
    return [n for n in pf.schema_arrow.names if n not in SKIP_COLUMNS]


def column_bytes(pf: pq.ParquetFile, columns: list[str]) -> int:
    md = pf.metadata
    total = 0
    for rg in range(md.num_row_groups):
        g = md.row_group(rg)
        for c in range(g.num_columns):
            col = g.column(c)
            top = col.path_in_schema.split(".")[0]
            if top in columns:
                total += col.total_compressed_size
    return total


def iter_rows(pf: pq.ParquetFile, columns: list[str], limit: int | None = None) -> Iterator[dict]:
    """Yield rows as dicts, one row group at a time, reading only `columns`."""
    n = 0
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=columns)
        for row in table.to_pylist():
            yield row
            n += 1
            if limit is not None and n >= limit:
                return


# --------------------------------------------------------------------------- images


def image_fields(row: dict) -> list[tuple[int, bytes]]:
    """Return [(n, bytes)] for the row's images, numbered to match `<image N>` placeholders.

    Columns are `image` (unnumbered) and `image 1`, `image 2`, ... The unnumbered column duplicates
    `image 1` when numbered columns exist; if it is a genuinely different image it is appended last.
    """
    numbered: dict[int, bytes] = {}
    unnumbered: bytes | None = None
    for key, val in row.items():
        m = IMAGE_COL_RE.match(key)
        if not m or not val or not val.get("bytes"):
            continue
        if m.group(1) is None:
            unnumbered = val["bytes"]
        else:
            numbered[int(m.group(1))] = val["bytes"]
    out = sorted(numbered.items())
    if unnumbered is not None:
        if not out:
            out = [(1, unnumbered)]
        elif hashlib.sha1(unnumbered).hexdigest() != hashlib.sha1(out[0][1]).hexdigest():
            out.append((max(numbered) + 1, unnumbered))
    return out


def save_image(data: bytes, images_dir: Path, max_side: int | None) -> dict:
    """Write the image as images/<sha1>.<ext> (skipping if present) and return its record."""
    sha1 = hashlib.sha1(data).hexdigest()
    with Image.open(io.BytesIO(data)) as img:
        fmt = img.format or "PNG"
        width, height = img.size
        ext = EXT.get(fmt, "png")
        out = images_dir / f"{sha1}.{ext}"
        if out.exists():
            return {"path": f"images/{out.name}", "sha1": sha1, "width": width, "height": height}
        images_dir.mkdir(parents=True, exist_ok=True)
        if max_side is not None and max(width, height) > max_side:
            img = img.convert("RGB") if ext == "jpg" else img.copy()
            img.thumbnail((max_side, max_side), Image.LANCZOS)
            img.save(out)
            width, height = img.size
        else:
            out.write_bytes(data)
    return {"path": f"images/{out.name}", "sha1": sha1, "width": width, "height": height}


# --------------------------------------------------------------------------- normalization


def qrels_fields(row: dict) -> tuple[str, str, int]:
    """Qrels columns are `query-id`/`corpus-id` in some subsets and `query_id`/`corpus_id` in others."""
    norm = {k.replace("_", "-"): v for k, v in row.items()}
    return str(norm["query-id"]), str(norm["corpus-id"]), int(norm["score"])



@dataclass
class SubsetStats:
    corpus_rows: int = 0
    query_rows: int = 0
    qrels_rows: int = 0
    corpus_images: int = 0
    query_images: int = 0
    unique_images: int = 0
    shards: dict[str, ShardStats] = field(default_factory=dict)

    @property
    def read_bytes(self) -> int:
        return sum(s.read_bytes for s in self.shards.values())

    @property
    def file_bytes(self) -> int:
        return sum(s.file_bytes for s in self.shards.values())


def _record(row: dict, images_dir: Path, max_side: int | None, extra: tuple[str, ...] = ()) -> tuple[dict, int]:
    images = []
    for n, data in image_fields(row):
        try:
            rec = save_image(data, images_dir, max_side)
        except Exception as e:  # corrupt image: keep the record, drop the image
            log.warning("row %s image %d unreadable: %s", row.get("id"), n, e)
            continue
        images.append({"n": n, **rec})
    out = {"id": str(row["id"]), "modality": row.get("modality"), "text": row.get("text") or "", "images": images}
    for k in extra:
        if k in row:
            out[k] = row[k]
    return out, len(images)


def download_subset(
    org: str,
    subset: str,
    out_dir: Path,
    max_image_side: int | None = 1024,
    query_max_image_side: int | None = None,
    limit: int | None = None,
    expected_corpus: int | None = None,
    expected_queries: int | None = None,
) -> SubsetStats:
    """Materialize one subset under out_dir.

    Resumable at two levels: each parquet shard is written to `.parts/<config>/<shard>.jsonl` with a
    `.done` marker (so a crash in a 53-shard corpus resumes at the failed shard), and each finished
    config file (`corpus.jsonl`, ...) gets its own `.done` marker. Corpus images are downscaled to
    `max_image_side`; query images to `query_max_image_side` (None keeps full resolution).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    stats = SubsetStats()
    seen_hashes: set[str] = set()

    for config, filename in (("corpus", "corpus.jsonl"), ("query", "queries.jsonl"), ("qrels", "qrels.tsv")):
        target = out_dir / filename
        marker = out_dir / f"{filename}.done"
        if marker.exists() and limit is None:
            log.info("%s/%s already done, skipping", subset, filename)
            with open(target) as f:
                n_lines = sum(1 for _ in f) - (1 if config == "qrels" else 0)
            setattr(stats, f"{config}_rows", n_lines)
            continue
        max_side = query_max_image_side if config == "query" else max_image_side
        shards = list_shards(org, subset, config)
        parts_dir = out_dir / ".parts" / config
        parts_dir.mkdir(parents=True, exist_ok=True)
        rows_written = 0
        part_files: list[Path] = []
        for shard in shards:
            if limit is not None and rows_written >= limit:
                break
            part = parts_dir / (Path(shard).stem + ".jsonl")
            part_done = part.with_suffix(".jsonl.done")
            part_files.append(part)
            if part_done.exists() and limit is None:
                with open(part) as f:
                    n = sum(1 for _ in f)
                rows_written += n
                log.info("%s/%s: %s already done (%d rows), skipping", subset, config, shard, n)
                continue
            url = shard_url(org, subset, shard)
            f, pf = open_remote_parquet(url)
            n_before = rows_written
            try:
                cols = projected_columns(pf)
                sstats = ShardStats(file_bytes=f.size, read_bytes=column_bytes(pf, cols))
                stats.shards[shard] = sstats
                log.info(
                    "%s/%s: %s rows=%d reading %.0f/%.0f MB (%d cols, skipping %s)",
                    subset, config, shard, pf.metadata.num_rows,
                    sstats.read_bytes / 1e6, sstats.file_bytes / 1e6, len(cols),
                    [c for c in pf.schema_arrow.names if c in SKIP_COLUMNS],
                )
                remaining = None if limit is None else limit - rows_written
                tmp = part.with_suffix(".jsonl.tmp")
                with open(tmp, "w") as out:
                    for row in iter_rows(pf, cols, remaining):
                        if config == "qrels":
                            q, d, score = qrels_fields(row)
                            out.write(f"{q}\t{d}\t{score}\n")
                        else:
                            extra = ("category", "question", "options", "answer") if config == "query" else ()
                            rec, n_img = _record(row, images_dir, max_side, extra)
                            if config == "query":
                                rec.setdefault("category", subset)
                                stats.query_images += n_img
                            else:
                                stats.corpus_images += n_img
                            seen_hashes.update(i["sha1"] for i in rec["images"])
                            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        rows_written += 1
                tmp.replace(part)
                if limit is None:
                    part_done.touch()
                log.info("%s/%s: %s -> %d rows (%d total so far)", subset, config, shard, rows_written - n_before, rows_written)
            finally:
                f.close()
        # concatenate parts into the final file
        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "w") as out:
            if config == "qrels":
                out.write("query-id\tcorpus-id\tscore\n")
            for part in part_files:
                with open(part) as f:
                    for line in f:
                        out.write(line)
        tmp.replace(target)
        if limit is None:
            marker.touch()
        setattr(stats, f"{config}_rows", rows_written)
        log.info("%s/%s: wrote %d rows -> %s", subset, config, rows_written, target)

    stats.unique_images = len(seen_hashes)
    if limit is None:
        if expected_corpus is not None and stats.corpus_rows and stats.corpus_rows != expected_corpus:
            raise RuntimeError(f"{subset}: corpus has {stats.corpus_rows} rows, expected {expected_corpus}")
        if expected_queries is not None and stats.query_rows and stats.query_rows != expected_queries:
            raise RuntimeError(f"{subset}: queries has {stats.query_rows} rows, expected {expected_queries}")
    return stats


# --------------------------------------------------------------------------- local readers


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_subset(data_dir: Path, subset: str) -> tuple[list[dict], list[dict], Path]:
    """(corpus records, query records, qrels path) for a materialized subset."""
    d = data_dir / subset
    return read_jsonl(d / "corpus.jsonl"), read_jsonl(d / "queries.jsonl"), d / "qrels.tsv"


def all_images(records: list[dict], data_dir: Path, subset: str) -> dict[str, Path]:
    """sha1 -> absolute image path across records (deduplicated)."""
    out: dict[str, Path] = {}
    for rec in records:
        for img in rec.get("images", []):
            out.setdefault(img["sha1"], data_dir / subset / img["path"])
    return out
