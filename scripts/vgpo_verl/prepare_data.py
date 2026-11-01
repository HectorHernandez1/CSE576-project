#!/usr/bin/env python
"""Build VERL parquet files and the matching cached MM-RQR reward targets.

Run this in the project's shared Sol environment before launching the separate
VGPO/VERL environment. The trainer consumes the generated parquet files; the
reward function reads the associated target cache.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mmrqr.common.config import REPO_ROOT, load_config  # noqa: E402
from mmrqr.train.grpo.run import load_training_examples, make_embedder  # noqa: E402

log = logging.getLogger("vgpo_verl_data")


def _prompt_text(example: dict) -> str:
    """Flatten MM-RQR's interleaved chat content into the fork's `<image>` prompt format."""
    messages = example["prompt"]
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError("expected one user prompt from the MM-RQR dataset")
    parts = []
    for item in messages[0]["content"]:
        if item.get("type") == "image":
            parts.append("<image>")
        elif item.get("type") == "text":
            text = item.get("text", "").strip()
            if text:
                parts.append(text)
    return "\n".join(parts)


def _row(example: dict) -> dict:
    # The upstream VGPO data loader stores `answer` as reward_model.ground_truth.
    # JSON keeps all MM-RQR reward context in that one field across parquet loaders.
    context = {
        "example_id": example["example_id"],
        "original_query": example["original_query"],
        "answer": example["answer"],
    }
    return {
        "problem": _prompt_text(example),
        "images": list(example["images"]),
        "answer": json.dumps(context, ensure_ascii=False),
        "data_source": "mmrqr_stackexchange",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="vgpo_verl_sol_full")
    parser.add_argument("--smoke", action="store_true", help="prepare 8 train and 4 dev examples")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs/vgpo_trl_sol.yaml"))
    parser.add_argument("--index-config", default=str(REPO_ROOT / "configs/index.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    cfg["run_name"] = args.run_name
    index_cfg = load_config(args.index_config)
    data_dir = Path(cfg["paths"]["train_data"])
    data_dir = data_dir if data_dir.is_absolute() else REPO_ROOT / data_dir
    train, dev = load_training_examples(cfg, index_cfg, data_dir, smoke=args.smoke)
    if args.smoke:
        train, dev = train[:8], dev[:4]
    if not train or not dev:
        raise SystemExit("VERL needs non-empty train and dev splits")

    from datasets import Dataset

    out_dir = REPO_ROOT / "data" / "vgpo_verl" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    Dataset.from_list([_row(x) for x in train]).to_parquet(str(out_dir / "train.parquet"))
    Dataset.from_list([_row(x) for x in dev]).to_parquet(str(out_dir / "dev.parquet"))

    reward_cfg = cfg["reward"]
    from mmrqr.train.grpo.reward import EmbeddingReward

    reward = EmbeddingReward(
        make_embedder(reward_cfg, __import__("mmrqr.common.embedding", fromlist=["Qwen3Embedder"]).Qwen3Embedder),
        reward_cfg["instruction"], reward_cfg["score"], reward_cfg["empty_completion_reward"],
    )
    target_path = REPO_ROOT / "runs" / "vgpo" / "verl" / args.run_name / "reward_targets.npz"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    count = reward.precompute(train + dev, cache=target_path, tag=reward_cfg["embedder"])
    log.info("wrote %d train / %d dev rows under %s; reward targets %s (%d computed)",
             len(train), len(dev), out_dir, target_path, count)


if __name__ == "__main__":
    main()
