"""Load configs/index.yaml and resolve paths relative to the repo root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "index.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    paths = cfg.setdefault("paths", {})
    for key, value in list(paths.items()):
        p = Path(value)
        paths[key] = p if p.is_absolute() else REPO_ROOT / p
    return cfg


def rewrite_template(index_cfg: dict, variant: str | None = None) -> str:
    """The rewrite prompt: `rewrite.prompt_template` of configs/index.yaml, or the named alternative under
    `rewrite.prompt_variants` when `variant` is set. Training (a run's `prompt.variant`), the policy's evaluation and
    the prompted baselines all take the prompt from here, so a variant trains and is scored with the same text."""
    rw = index_cfg["rewrite"]
    if not variant:
        return rw["prompt_template"]
    variants = rw.get("prompt_variants") or {}
    if variant not in variants:
        raise KeyError(f"unknown rewrite prompt variant {variant!r}; rewrite.prompt_variants has {sorted(variants)}")
    return variants[variant]


def model_slug(model_name: str) -> str:
    """'Qwen/Qwen2-VL-2B-Instruct' -> 'Qwen2-VL-2B-Instruct' (safe directory name)."""
    return model_name.split("/")[-1].replace(" ", "_")


class ArtifactLayout:
    """Where each pipeline stage writes, given the captioner and embedder in use.

    artifacts/captions/<captioner>/captions.jsonl
    artifacts/embeddings/<captioner>/<embedder>/<subset>/{doc_ids.json, doc_emb.npy, meta.json}
    artifacts/index/<captioner>/<subset>/bm25/                 (BM25 depends on captions only)
    artifacts/index/<captioner>/<subset>/<embedder>/dense/     (dense depends on both)
    """

    def __init__(self, artifacts_dir: Path, captioner: str, embedder: str | None = None):
        self.root = Path(artifacts_dir)
        self.captioner = model_slug(captioner)
        self.embedder = model_slug(embedder) if embedder else None

    @property
    def captions_file(self) -> Path:
        return self.root / "captions" / self.captioner / "captions.jsonl"

    def embeddings_dir(self, subset: str) -> Path:
        assert self.embedder, "embedder required"
        return self.root / "embeddings" / self.captioner / self.embedder / subset

    def bm25_index_dir(self, subset: str) -> Path:
        return self.root / "index" / self.captioner / subset

    def dense_index_dir(self, subset: str) -> Path:
        assert self.embedder, "embedder required"
        return self.root / "index" / self.captioner / subset / self.embedder
