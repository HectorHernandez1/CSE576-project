"""Run VGPO through TRL while reusing the project's existing data and reward functions."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from ...common.config import REPO_ROOT
from .trl_trainer import make_vgpo_trainer_class

log = logging.getLogger(__name__)


def train_trl_vgpo(cfg: dict, index_cfg: dict, helpers: dict, smoke: bool = False, resume: bool = False) -> Path:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from ...common.embedding import Qwen3Embedder
    load_processor = helpers["load_processor"]

    if cfg["grpo"].get("use_vllm", True):
        helpers["patch_vllm_engine"](helpers["vllm_engine_kwargs"](cfg))
    VGPOTrainer = make_vgpo_trainer_class(GRPOTrainer)

    run_dir = helpers["run_dir_for"](cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["paths"]["train_data"])
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    train_ex, dev_ex = helpers["load_training_examples"](cfg, index_cfg, data_dir, smoke)

    grpo = dict(cfg["grpo"])
    if smoke:
        grpo = helpers["smoke_overrides"](grpo, keep=set(cfg.get("_set_keys", {}).get("grpo", ())))
    reward_cfg = cfg["reward"]
    embedder = helpers["make_embedder"](reward_cfg, Qwen3Embedder)
    free_tokens = reward_cfg.get("length_free_tokens", 0)
    if free_tokens >= grpo["max_completion_length"]:
        free_tokens = grpo["max_completion_length"] // 4
    reward = helpers["EmbeddingReward"](
        embedder, reward_cfg["instruction"], reward_cfg["score"], reward_cfg["empty_completion_reward"],
        length_penalty=reward_cfg.get("length_penalty", 0.0), length_free_tokens=free_tokens,
        max_completion_tokens=grpo["max_completion_length"],
    )
    n = reward.precompute(
        train_ex + dev_ex, cache=helpers["targets_cache_path"](reward_cfg, run_dir), tag=reward_cfg["embedder"]
    )
    log.info("reward targets ready (%d computed)", n)

    args = GRPOConfig(output_dir=str(run_dir / "checkpoints"), run_name=cfg["run_name"], **grpo)
    policy = cfg["policy"]
    processor = load_processor(AutoProcessor, policy)
    trainer = VGPOTrainer(
        model=policy["model"], reward_funcs=[reward], args=args,
        train_dataset=helpers["to_dataset"](train_ex),
        eval_dataset=(helpers["to_dataset"](dev_ex) if dev_ex and grpo.get("eval_strategy", "no") != "no" else None),
        processing_class=processor, peft_config=helpers["build_lora"](policy), vgpo_config=cfg["vgpo"],
    )
    (run_dir / "config.resolved.json").write_text(json.dumps({"grpo": cfg, "smoke": smoke}, indent=2, default=str))
    trainer.train(resume_from_checkpoint=helpers["resume_from"](run_dir, resume) or None)

    merged_dir = run_dir / "merged"
    if helpers["build_lora"](policy) is None:
        trainer.model.save_pretrained(str(merged_dir), safe_serialization=True)
    else:
        trainer.save_model(str(run_dir / "adapter"))
        trainer.model.merge_and_unload().save_pretrained(str(merged_dir), safe_serialization=True)
    processor.save_pretrained(str(merged_dir))
    log.info("done; evaluate with bash scripts/vgpo_trl/03_eval_policy.sh %s", cfg["run_name"])
    return merged_dir
