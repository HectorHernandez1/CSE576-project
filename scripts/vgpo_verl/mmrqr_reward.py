"""Batch reward bridge for the paper's VERL/EasyR1 reward-manager interface."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

_targets: dict[str, tuple[np.ndarray, float]] | None = None
_embedder = None
_tokenizer = None


def _load_targets() -> dict[str, tuple[np.ndarray, float]]:
    global _targets
    if _targets is None:
        path = Path(os.environ["MMRQR_VERL_REWARD_TARGETS"])
        with np.load(path, allow_pickle=False) as z:
            _targets = {
                str(eid): (vec.copy(), float(cos))
                for eid, vec, cos in zip(z["ids"], z["answer_emb"], z["base_cos"], strict=True)
            }
    return _targets


def _load_models():
    global _embedder, _tokenizer
    if _embedder is None:
        from mmrqr.common.embedding import Qwen3Embedder

        _embedder = Qwen3Embedder(
            os.environ.get("MMRQR_VERL_REWARD_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
            max_length=int(os.environ.get("MMRQR_VERL_REWARD_MAX_LENGTH", "2048")),
            batch_size=int(os.environ.get("MMRQR_VERL_REWARD_BATCH_SIZE", "16")),
            device=os.environ.get("MMRQR_VERL_REWARD_DEVICE", "cpu"),
        )
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(
            os.environ.get("MMRQR_VERL_POLICY_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"),
            use_fast=True,
        )
    return _embedder, _tokenizer


def _context(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    raise TypeError(f"unexpected MM-RQR ground_truth type: {type(value).__name__}")


def compute_score(reward_inputs: list[dict]) -> list[dict[str, float]]:
    """Return embedding gain minus the same length shaping as the TRL recipe."""
    if not isinstance(reward_inputs, list):
        raise TypeError("MM-RQR VERL reward requires reward_type=batch")
    contexts = [_context(item["ground_truth"]) for item in reward_inputs]
    targets = _load_targets()
    embedder, tokenizer = _load_models()
    texts = [str(item.get("response", "")).strip() for item in reward_inputs]
    instruction = os.environ.get(
        "MMRQR_VERL_REWARD_INSTRUCTION",
        "Retrieve relevant documents that help answer the question.",
    )
    score_mode = os.environ.get("MMRQR_VERL_REWARD_SCORE", "rewrite")
    queries = [
        f"{ctx['original_query'].strip()}\n{text}" if score_mode == "append" and text else text
        for ctx, text in zip(contexts, texts, strict=True)
    ]
    valid = [i for i, query in enumerate(queries) if query]
    vectors = embedder.encode_queries([queries[i] for i in valid], instruction) if valid else []
    raw = [float(os.environ.get("MMRQR_VERL_EMPTY_REWARD", "-1"))] * len(texts)
    for i, vec in zip(valid, vectors, strict=True):
        eid = str(contexts[i]["example_id"])
        if eid not in targets:
            raise KeyError(f"reward target cache {os.environ['MMRQR_VERL_REWARD_TARGETS']} lacks {eid}")
        answer_vec, base_cos = targets[eid]
        raw[i] = float(answer_vec @ vec) - base_cos

    length_penalty = float(os.environ.get("MMRQR_VERL_LENGTH_PENALTY", "0.05"))
    free_tokens = int(os.environ.get("MMRQR_VERL_LENGTH_FREE_TOKENS", "128"))
    max_tokens = int(os.environ.get("MMRQR_VERL_MAX_RESPONSE_LENGTH", "500"))
    span = max(1, max_tokens - free_tokens)
    results = []
    for i, text in enumerate(texts):
        token_count = len(tokenizer.encode(text, add_special_tokens=False)) if text else 0
        penalty = length_penalty * min(1.0, max(0.0, (token_count - free_tokens) / span))
        value = raw[i] - penalty if text else raw[i]
        results.append({"overall": value, "embedding_gain": raw[i], "length_penalty": penalty})
    return results
