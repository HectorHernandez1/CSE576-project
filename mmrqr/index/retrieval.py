"""Stage-2 retrievers over a built index. Both return a TREC-style run: {query_id: {doc_id: score}}."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..common.evaluation import Run
from .indexing import load_bm25, load_dense, tokenize

log = logging.getLogger(__name__)


class DenseRetriever:
    def __init__(self, index_dir: Path):
        self.index, self.doc_ids = load_dense(index_dir)

    def search(self, query_ids: list[str], query_vecs: np.ndarray, k: int = 100) -> Run:
        k = min(k, self.index.ntotal)
        scores, idx = self.index.search(np.ascontiguousarray(query_vecs, dtype=np.float32), k)
        run: Run = {}
        for qid, s_row, i_row in zip(query_ids, scores, idx):
            run[qid] = {self.doc_ids[i]: float(s) for s, i in zip(s_row, i_row) if i >= 0}
        return run


class BM25Retriever:
    def __init__(self, index_dir: Path):
        self.retriever, self.doc_ids, self.stemmer_lang = load_bm25(index_dir)

    def search(self, query_ids: list[str], query_texts: list[str], k: int = 100) -> Run:
        k = min(k, len(self.doc_ids))
        tokens = tokenize(query_texts, self.stemmer_lang, return_ids=False)
        idx, scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        run: Run = {}
        for qid, s_row, i_row in zip(query_ids, scores, idx):
            run[qid] = {self.doc_ids[int(i)]: float(s) for s, i in zip(s_row, i_row)}
        return run
