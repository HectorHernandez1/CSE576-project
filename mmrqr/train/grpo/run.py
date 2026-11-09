"""Wire the dataset, reward and TRL's GRPOTrainer together for one run (configs/grpo.yaml).

The trainer does the RL: for each prompt it samples `num_generations` rewrites (vLLM, colocated on the same
GPU), scores them with the reward, normalizes rewards within the group (the "group relative" part), and takes a
clipped policy-gradient step on the LoRA weights with a KL penalty toward the untrained model. We only supply
the data, the reward and the settings. At the end the adapter is merged into the base weights so the policy
loads in vLLM like any other model.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from ...common.config import REPO_ROOT, model_slug, rewrite_template
from .data import TARGETS, load_examples, sample_examples, to_dataset
from .reward import EmbeddingReward

log = logging.getLogger(__name__)


def run_dir_for(cfg: dict) -> Path:
    runs = Path(cfg["paths"]["runs_dir"])
    return (runs if runs.is_absolute() else REPO_ROOT / runs) / cfg["run_name"]


SMOKE_OVERRIDES = dict(num_generations=4, per_device_train_batch_size=4, gradient_accumulation_steps=1,
                       steps_per_generation=1, max_steps=3, save_steps=2, eval_strategy="no", logging_steps=1,
                       max_completion_length=64, num_completions_to_print=1)


def smoke_overrides(grpo: dict, keep: set[str] | frozenset[str] = frozenset()) -> dict:
    """A few tiny steps that exercise every stage: generation, reward, backward, checkpoint, merge. Keys in `keep`
    (the ones a `--set` named explicitly) are left as the caller set them."""
    g = dict(grpo)
    g.update({k: v for k, v in SMOKE_OVERRIDES.items() if k not in keep})
    return g


def resume_from(run_dir: Path, resume: bool) -> bool:
    """`--resume` continues from the run's last checkpoint when there is one and starts fresh otherwise, so a
    watchdog or an sbatch script can always pass it (the HF Trainer raises when asked to resume with no checkpoint)."""
    if resume and not any((run_dir / "checkpoints").glob("checkpoint-*")):
        log.info("--resume given but no checkpoint under %s yet: starting fresh", run_dir / "checkpoints")
        return False
    return resume


def build_lora(policy_cfg: dict):
    """LoRA config from `policy.lora`, or None (full fine-tuning) when it is null or absent."""
    lora = policy_cfg.get("lora")
    if not lora:
        return None
    from peft import LoraConfig

    return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                      target_modules=lora["target_modules"], task_type="CAUSAL_LM")


def vllm_engine_kwargs(cfg: dict) -> dict:
    """Engine settings the trainer's `GRPOConfig` has no field for.

    The trainer tokenizes each prompt with our processor (`policy.max_pixels`) and hands vLLM the token ids plus
    the images; vLLM re-processes the images with its own copy of the processor, so both must use the same pixel
    budget or they disagree on the number of vision tokens and vLLM rejects the prompt. The image limit matches
    `data.max_images`.
    """
    out: dict = {}
    if cfg["policy"].get("max_pixels"):
        out["mm_processor_kwargs"] = {"max_pixels": cfg["policy"]["max_pixels"]}
    if cfg["data"].get("max_images"):
        out["limit_mm_per_prompt"] = {"image": cfg["data"]["max_images"]}
    return out


def patch_vllm_engine(extra: dict) -> None:
    """TRL 1.14 builds the colocated engine with a fixed `LLM(...)` call; wrap the class it calls to add `extra`."""
    import trl.generation.vllm_generation as vg

    original = getattr(vg.LLM, "_mmrqr_original", vg.LLM)

    def LLM(*args, **kwargs):
        return original(*args, **{**extra, **kwargs})

    LLM._mmrqr_original = original
    vg.LLM = LLM


def load_processor(AutoProcessor, policy: dict):
    """The policy's processor with the trainer's padding convention.

    TRL left-pads the prompt ids it generates from, but re-runs our processor (with `padding=True`) to get the
    multimodal tensors; the per-token image map it returns (`mm_token_type_ids`) is padded on the processor's
    side, right for Qwen, so it shifts off the ids whenever the prompts in a batch differ in length and the
    model's rotary positions fail with a shape mismatch. TRL sets left padding only when it loads the processor
    itself, so we do the same here.
    """
    processor = AutoProcessor.from_pretrained(policy["model"], max_pixels=policy.get("max_pixels"),
                                              padding_side="left", truncation_side="left")
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    return processor


def train(cfg: dict, index_cfg: dict, smoke: bool = False, resume: bool = False) -> Path:
    """Train one run; returns the merged-model directory. Heavy imports happen here, not at module load."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # see index/captioning.py
    from transformers import AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from ...common.embedding import Qwen3Embedder

    if cfg["grpo"].get("use_vllm", True):
        patch_vllm_engine(vllm_engine_kwargs(cfg))
    return _train(cfg, index_cfg, smoke, resume, AutoProcessor, GRPOConfig, GRPOTrainer, Qwen3Embedder)


def load_training_examples(cfg: dict, index_cfg: dict, data_dir: Path, smoke: bool) -> tuple[list[dict], list[dict]]:
    """The train and dev examples of a run: captions in, prompts built, `data.max_*` and `data.train_sample` applied."""
    captions = load_captions(index_cfg)
    instruction = rewrite_template(index_cfg, cfg["prompt"].get("variant")).format(task=cfg["prompt"]["task"]).strip()
    template = index_cfg["text_assembly"]["image_template"]
    d = cfg["data"]
    limit_train = 64 if smoke else d.get("max_train")
    limit_dev = 16 if smoke else d.get("max_dev")
    target = reward_target(cfg)
    if target != "section":
        log.info("reward target: %s (data.target); the targets cache is tagged with it", target)
    train_ex = load_examples(data_dir, "train", captions, instruction, template, d.get("max_images"), limit_train, target)
    dev_ex = load_examples(data_dir, "dev", captions, instruction, template, d.get("max_images"), limit_dev, target)
    if not train_ex:
        raise SystemExit(f"no training examples under {data_dir}; run scripts/train/01_build_stackexchange.py")
    if not smoke and d.get("train_sample"):
        train_ex = sample_examples(train_ex, int(d["train_sample"]), seed=int(d.get("sample_seed", 0)))
        log.info("train pool: a fixed sample of %d questions (data.train_sample, seed %s)", len(train_ex), d.get("sample_seed", 0))
    return train_ex, dev_ex


def reward_target(cfg: dict) -> str:
    """`data.target` (section, title or title_section; a config without the key means section)."""
    target = cfg["data"].get("target") or "section"
    if target not in TARGETS:
        raise SystemExit(f"data.target must be one of {TARGETS}, got {target!r}")
    return target


def reward_targets_tag(cfg: dict) -> str:
    """What a targets cache is keyed by: the reward embedder, plus the target when it is not the record's answer, so a
    cache of section vectors is never read by a title run of the same embedder (`reward.targets_cache` shares caches)."""
    target = reward_target(cfg)
    embedder = cfg["reward"]["embedder"]
    return embedder if target == "section" else f"{embedder} target={target}"


def make_embedder(r: dict, Qwen3Embedder):
    """The frozen reward embedder; `reward.device` puts it on its own card (cuda:1 in a two-GPU job) when set."""
    return Qwen3Embedder(r["embedder"], max_length=r["max_length"], batch_size=r["batch_size"], device=r.get("device"))


def targets_cache_path(r: dict, run_dir: Path) -> Path:
    """Where the reward targets live: `reward.targets_cache` (shared between runs of the same embedder) or the run's own."""
    if r.get("targets_cache"):
        p = Path(r["targets_cache"])
        return p if p.is_absolute() else REPO_ROOT / p
    return run_dir / "targets.npz"


def copy_weights(model, saved) -> int:
    """Copy every tensor of `saved` (a model loaded from a checkpoint) into the live `model`; refuse a partial match.
    Returns the number of tensors copied."""
    result = model.load_state_dict(saved.state_dict(), strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("the resumed checkpoint does not match the policy: "
                           f"{len(result.missing_keys)} missing (e.g. {result.missing_keys[:3]}), "
                           f"{len(result.unexpected_keys)} unexpected (e.g. {result.unexpected_keys[:3]})")
    return len(saved.state_dict())


def patch_resume_loader(trainer, full_weights: bool) -> None:
    """Make a full fine-tune's `--resume` actually load the saved weights. HF Trainer's `_load_from_checkpoint`
    (transformers 5.17) reads `model.safetensors` and calls `load_state_dict(strict=False)` with the names as saved,
    but `save_pretrained` writes Qwen2.5-VL's original names (`model.layers.*`, `visual.*`) where the module has
    `model.language_model.*` and `model.visual.*`: every key was "missing", nothing loaded, only a warning was logged,
    and run 30 (Nov 9, 2026, the first resume of a finished Sol run) trained the base model under a step counter at
    300 (KL 0.0001 where run 28 ended at 0.05). `from_pretrained` applies the name conversion, so the replacement
    loads the checkpoint through it on the CPU, in the policy's dtype, and copies the tensors over, refusing a partial
    load. A LoRA run keeps the Trainer's loader (it restores the adapter, whose names match)."""
    if not full_weights:
        return

    def load(resume_from_checkpoint, model=None):
        model = model if model is not None else trainer.model
        saved = type(model).from_pretrained(str(resume_from_checkpoint), dtype=next(model.parameters()).dtype,
                                            device_map="cpu")
        n = copy_weights(model, saved)
        del saved
        log.info("resumed %d tensors from %s into the policy", n, resume_from_checkpoint)

    trainer._load_from_checkpoint = load


def _train(cfg, index_cfg, smoke, resume, AutoProcessor, GRPOConfig, GRPOTrainer, Qwen3Embedder) -> Path:
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["paths"]["train_data"])
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    train_ex, dev_ex = load_training_examples(cfg, index_cfg, data_dir, smoke)

    grpo = smoke_overrides(cfg["grpo"], keep=set(cfg.get("_set_keys", {}).get("grpo", ()))) if smoke else cfg["grpo"]
    r = cfg["reward"]
    embedder = make_embedder(r, Qwen3Embedder)
    free_tokens = r.get("length_free_tokens", 0)
    if free_tokens >= grpo["max_completion_length"]:  # smoke shrinks the budget to 64; keep the penalty's shape, scaled
        free_tokens = grpo["max_completion_length"] // 4
        log.info("length_free_tokens %s >= max_completion_length %s: using %s for this (smoke) run",
                 r.get("length_free_tokens"), grpo["max_completion_length"], free_tokens)
    floor_tokens = r.get("length_floor_tokens", 0) or 0
    if floor_tokens >= grpo["max_completion_length"]:  # the same for the floor (a smoke run's budget is 64 tokens)
        floor_tokens = grpo["max_completion_length"] // 4
        log.info("length_floor_tokens %s >= max_completion_length %s: using %s for this (smoke) run",
                 r.get("length_floor_tokens"), grpo["max_completion_length"], floor_tokens)
    reward = EmbeddingReward(embedder, r["instruction"], r["score"], r["empty_completion_reward"],
                             length_penalty=r.get("length_penalty", 0.0),
                             length_free_tokens=free_tokens,
                             max_completion_tokens=grpo["max_completion_length"],
                             length_floor_tokens=floor_tokens,
                             length_floor_penalty=r.get("length_floor_penalty", 0.0) or 0.0,
                             completion_part=r.get("completion_part") or "whole")
    t0 = time.time()
    n = reward.precompute(train_ex + dev_ex, cache=targets_cache_path(r, run_dir), tag=reward_targets_tag(cfg))
    log.info("reward targets ready (%d computed, %.0f s); mean base cos %.3f", n, time.time() - t0,
             sum(reward.base_cos.values()) / len(reward.base_cos))

    args = GRPOConfig(output_dir=str(run_dir / "checkpoints"), run_name=cfg["run_name"], **grpo)
    policy = cfg["policy"]
    processor = load_processor(AutoProcessor, policy)
    trainer = GRPOTrainer(
        model=policy["model"],
        reward_funcs=[reward],
        args=args,
        train_dataset=to_dataset(train_ex),
        eval_dataset=to_dataset(dev_ex) if dev_ex and grpo.get("eval_strategy", "no") != "no" else None,
        processing_class=processor,
        peft_config=build_lora(policy),
    )
    patch_resume_loader(trainer, full_weights=build_lora(policy) is None)
    (run_dir / "config.resolved.json").write_text(json.dumps({"grpo": cfg, "smoke": smoke}, indent=2, default=str))
    log.info("training %s: %d train / %d dev examples -> %s", policy["model"], len(train_ex), len(dev_ex), run_dir)
    trainer.train(resume_from_checkpoint=resume_from(run_dir, resume) or None)

    merged_dir = run_dir / "merged"
    if build_lora(policy) is None:  # full fine-tuning: the trained weights are the policy
        log.info("saving the fine-tuned %s -> %s", model_slug(policy["model"]), merged_dir)
        trainer.model.save_pretrained(str(merged_dir), safe_serialization=True)
    else:
        trainer.save_model(str(run_dir / "adapter"))
        log.info("merging the adapter into %s -> %s", model_slug(policy["model"]), merged_dir)
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
    processor.save_pretrained(str(merged_dir))
    log.info("done; evaluate with scripts/grpo/03_eval_policy.sh %s", cfg["run_name"])
    return merged_dir


def load_captions(index_cfg: dict) -> dict[str, str]:
    """sha1 -> caption from the shared caption cache (same file the MRMR index uses)."""
    from ...common.config import ArtifactLayout

    layout = ArtifactLayout(index_cfg["paths"]["artifacts_dir"], index_cfg["captioning"]["model"])
    out: dict[str, str] = {}
    if layout.captions_file.exists():
        with open(layout.captions_file) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["sha1"]] = rec["caption"]
    log.info("caption cache %s: %d entries", layout.captions_file, len(out))
    return out
