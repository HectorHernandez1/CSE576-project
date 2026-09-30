"""Build, save and load the dense (FAISS exact inner product) and BM25 indexes for one subset.

Layout under an index directory:
    dense/faiss.index, dense/doc_ids.json
    bm25/  (bm25s native format) + bm25/doc_ids.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
# faiss-cpu logs a harmless ModuleNotFoundError for each missing AVX build before falling back
logging.getLogger("faiss.loader").setLevel(logging.WARNING)


# --------------------------------------------------------------------------- dense


def build_flat_index(embeddings: np.ndarray):
    import faiss

    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def save_dense(index_dir: Path, index, doc_ids: list[str]) -> None:
    import faiss

    d = index_dir / "dense"
    d.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(d / "faiss.index"))
    (d / "doc_ids.json").write_text(json.dumps(doc_ids))
    log.info("saved dense index: %d vectors, dim %d -> %s", index.ntotal, index.d, d)


def load_dense(index_dir: Path):
    import faiss

    d = index_dir / "dense"
    index = faiss.read_index(str(d / "faiss.index"))
    doc_ids = json.loads((d / "doc_ids.json").read_text())
    assert index.ntotal == len(doc_ids), f"{index.ntotal} vectors vs {len(doc_ids)} ids"
    return index, doc_ids


# --------------------------------------------------------------------------- bm25


def _stemmer(lang: str | None):
    if not lang:
        return None
    import Stemmer

    return Stemmer.Stemmer(lang)


def tokenize(texts: list[str], stemmer_lang: str | None = "english", return_ids: bool = True):
    import bm25s

    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer(stemmer_lang), return_ids=return_ids, show_progress=False)


def build_bm25(texts: list[str], k1: float = 1.5, b: float = 0.75, stemmer_lang: str | None = "english"):
    import bm25s

    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(tokenize(texts, stemmer_lang), show_progress=False)
    return retriever


def save_bm25(index_dir: Path, retriever, doc_ids: list[str], stemmer_lang: str | None = "english") -> None:
    d = index_dir / "bm25"
    d.mkdir(parents=True, exist_ok=True)
    retriever.save(str(d))
    (d / "doc_ids.json").write_text(json.dumps(doc_ids))
    (d / "meta.json").write_text(json.dumps({"stemmer": stemmer_lang}))
    log.info("saved bm25 index: %d docs -> %s", len(doc_ids), d)


def load_bm25(index_dir: Path):
    import bm25s

    d = index_dir / "bm25"
    retriever = bm25s.BM25.load(str(d))
    doc_ids = json.loads((d / "doc_ids.json").read_text())
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {"stemmer": "english"}
    return retriever, doc_ids, meta["stemmer"]
