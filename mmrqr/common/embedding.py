"""Frozen text embedder (Qwen3-Embedding) used by stage 2 and, later, by the GRPO reward.

Follows the Qwen3-Embedding model card: last-token pooling, left padding, L2-normalized vectors,
queries prefixed with "Instruct: <task>\nQuery:<text>", documents encoded as plain text.
"""

from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)


def format_query(instruction: str, text: str) -> str:
    return f"Instruct: {instruction}\nQuery:{text}"


class Qwen3Embedder:
    def __init__(
        self,
        model_name: str,
        max_length: int = 2048,
        dtype: str = "bfloat16",
        batch_size: int = 32,
        device: str | None = None,
    ):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            model_name,
            model_kwargs={"dtype": getattr(torch, dtype)},
            tokenizer_kwargs={"padding_side": "left"},
            device=device,
        )
        self.model.max_seq_length = max_length
        log.info("loaded %s (max_len=%d, dtype=%s, dim=%d)", model_name, max_length, dtype, self.dim)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode_docs(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        return self._encode(texts, show_progress)

    def encode_queries(self, texts: list[str], instruction: str, show_progress: bool = False) -> np.ndarray:
        return self._encode([format_query(instruction, t) for t in texts], show_progress)

    def _encode(self, texts: list[str], show_progress: bool) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.ascontiguousarray(emb, dtype=np.float32)
