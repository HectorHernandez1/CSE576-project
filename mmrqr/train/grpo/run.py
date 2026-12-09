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
import re
import time
from pathlib import Path

from ...common.config import REPO_ROOT, model_slug, rewrite_template
from .data import TARGETS, load_examples, mix_examples, sample_examples, to_dataset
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


def resume_from(run_dir: Path, resume: bool) -> bool | str:
    """`--resume` continues from the run's newest complete checkpoint and starts fresh when there is none, so a
    watchdog or an sbatch script can always pass it (the HF Trainer raises when asked to resume with no checkpoint).
    Complete means `trainer_state.json` is there, the last file a save writes: a job killed at its time limit in the
    middle of a save leaves a newer folder without it, which the Trainer's own "last checkpoint" would pick and fail
    on in every restart (Nov 29, 2026: a 7B job reached its step-100 save minutes before its limit)."""
    if not resume:
        return False
    found = sorted((run_dir / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    done = [p for p in found if (p / "trainer_state.json").is_file()]
    if not done:
        log.info("--resume given but no complete checkpoint under %s yet: starting fresh", run_dir / "checkpoints")
        return False
    if found[-1] != done[-1]:
        log.warning("%s has no trainer_state.json (a save cut short): resuming from %s", found[-1].name, done[-1].name)
    return str(done[-1])


def build_lora(policy_cfg: dict):
    """LoRA config from `policy.lora`, or None (full fine-tuning) when it is null or absent."""
    lora = policy_cfg.get("lora")
    if not lora:
        return None
    from peft import LoraConfig

    return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                      target_modules=lora["target_modules"], task_type="CAUSAL_LM")


def model_init_kwargs(policy_cfg: dict, grpo: dict) -> dict:
    """`grpo.model_init_kwargs`, plus the placement of a policy too large for one card. `policy.max_memory` lists the
    weight budget of each card in order ([11GiB, 24GiB]); the layers are then laid out card after card (device_map
    sequential), one process, no distributed training. TRL loads the frozen reference model with the same arguments,
    so it gets the same layout, and the gradients sit beside their weights: a card carries about three times its
    budget. vLLM takes its share (grpo.vllm_gpu_memory_utilization) on the first card. A card that is not the last
    gets its budget minus the largest block (the 7B's output layer, 2 GiB in fp32): 15GiB places 12.4 GiB. On the
    command line the list is written without brackets (`--set policy.max_memory=15GiB,24GiB`)."""
    kw = dict(grpo.get("model_init_kwargs") or {})
    split = policy_cfg.get("max_memory")
    if isinstance(split, str):
        split = [part.strip() for part in split.split(",")]
    if split:
        bad = [m for m in split if not re.fullmatch(r"\d+(\.\d+)?\s*(GiB|GB|MiB|MB)", str(m))]
        if bad or len(split) < 2:
            raise ValueError(f"policy.max_memory must list a size per card, like [15GiB, 24GiB]; got {split!r}")
        kw.update(device_map="sequential", max_memory={i: m for i, m in enumerate(split)})
    return kw


def log_gpu_layout(trainer) -> None:
    """One line per card before the first step: the policy's and the reference model's weights on it and everything in
    use (vLLM's share and the reward embedder included). The gradients come on top of the policy's weights at the first
    backward pass; a two-card run (policy.max_memory) is sized from these lines."""
    import torch

    if not torch.cuda.is_available():
        return

    def weights(model) -> dict:
        out: dict = {}
        for prm in model.parameters():
            out[str(prm.device)] = out.get(str(prm.device), 0) + prm.numel() * prm.element_size()
        return {d: round(n / 2**30, 1) for d, n in sorted(out.items())}

    log.info("policy weights (GiB): %s; reference model: %s", weights(trainer.model),
             weights(trainer.ref_model) if getattr(trainer, "ref_model", None) is not None else "none")
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        log.info("cuda:%d before the first step: %.1f of %.1f GiB in use", i, (total - free) / 2**30, total / 2**30)


def log_gpu_peak() -> None:
    """One line per card after training: the most this process had allocated on it (weights, gradients, reference
    model, reward embedder, activations, and vLLM, which runs in this process)."""
    import torch

    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        log.info("cuda:%d peak during training: %.1f GiB allocated, %.1f GiB reserved of %.1f GiB", i,
                 torch.cuda.max_memory_allocated(i) / 2**30, torch.cuda.max_memory_reserved(i) / 2**30,
                 torch.cuda.mem_get_info(i)[1] / 2**30)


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


STOPPED_EARLY = 75   # 02_train.py's exit status when --stop-after ended the job at a checkpoint before the last step


def stop_at_checkpoint(base, steps: int):
    """A trainer callback that ends this job at the first checkpoint at least `steps` steps after the one it started
    from (`--stop-after`), so a run longer than one job's time limit is cut at checkpoints and no step is trained
    twice. The step's dev eval and its checkpoint are still written (the trainer does both after `on_step_end`).
    The last step of the run is never cut: the run then finishes as usual. `base` is transformers' TrainerCallback."""

    class StopAtCheckpoint(base):
        start = None

        def on_step_end(self, args, state, control, **kwargs):
            if self.start is None:
                self.start = state.global_step - 1          # the step this job began from (0, or the checkpoint's)
            if (state.global_step - self.start >= steps and state.global_step % args.save_steps == 0
                    and state.global_step < state.max_steps):
                log.info("--stop-after %d: stopping at step %d of %d, after its checkpoint", steps, state.global_step,
                         state.max_steps)
                control.should_save = True
                control.should_training_stop = True
            return control

    return StopAtCheckpoint()


def train(cfg: dict, index_cfg: dict, smoke: bool = False, resume: bool = False,
          stop_after: int | None = None) -> Path | None:
    """Train one run; returns the merged-model directory, or None when `stop_after` ended this job at a checkpoint
    before the run's last step (nothing is merged; `--resume` continues). Heavy imports happen here, not at module
    load."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # see index/captioning.py
    from transformers import AutoProcessor, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from ...common.embedding import Qwen3Embedder

    if cfg["grpo"].get("use_vllm", True):
        patch_vllm_engine(vllm_engine_kwargs(cfg))
    callbacks = [stop_at_checkpoint(TrainerCallback, stop_after)] if stop_after else []
    return _train(cfg, index_cfg, smoke, resume, AutoProcessor, GRPOConfig, GRPOTrainer, Qwen3Embedder, callbacks)


SOURCE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")   # a source's name is part of a file name and of metric names


def data_sources(cfg: dict) -> list[dict] | None:
    """`data.sources` of a mixed run as [{name, dir, target, share}], directories resolved against the repo root; None
    for a run on `paths.train_data` alone (every run before run 34). The config names each training set with its
    directory, the reward target its records are scored against and its share of the pool:

        data:
          sources:
            stackexchange: {dir: data/stackexchange, target: section, share: 0.5}
            evqa: {dir: data/evqa, target: title_section, share: 0.5}
    """
    sources = cfg["data"].get("sources")
    if not sources:
        return None
    if len(sources) < 2:
        raise SystemExit("data.sources mixes training sets and needs at least two; a single set is paths.train_data")
    out = []
    for name, s in sources.items():
        if not SOURCE_NAME_RE.match(str(name)):
            raise SystemExit(f"data.sources: {name!r} is not a usable name (lower-case letters, digits, underscores)")
        target = s.get("target") or "section"
        if target not in TARGETS:
            raise SystemExit(f"data.sources.{name}.target must be one of {TARGETS}, got {target!r}")
        d = Path(s["dir"])
        out.append({"name": name, "dir": d if d.is_absolute() else REPO_ROOT / d, "target": target, "share": float(s["share"])})
    return out


def train_data_dir(cfg: dict) -> Path | None:
    """`paths.train_data` resolved against the repo root; None for a mixed run, whose sets are in `data.sources`."""
    if data_sources(cfg):
        return None
    data_dir = Path(cfg["paths"]["train_data"])
    return data_dir if data_dir.is_absolute() else REPO_ROOT / data_dir


def load_mixed_examples(cfg: dict, sources: list[dict], captions, instruction: str, template: str,
                        smoke: bool) -> tuple[list[dict], list[dict]]:
    """Train and dev pools of a mixed run. Train: `data.train_sample` examples (null = the largest pool the shares
    allow), a fixed sample of each source under `data.sample_seed`. Dev: `data.max_dev` examples, the first ones of
    each source's dev file. A smoke run mixes 64 and 16 from the first 64 records of each source."""
    d = cfg["data"]
    if d.get("max_train"):
        raise SystemExit("data.max_train does not apply to a mixed run (data.sources); data.train_sample sets the pool size")
    shares = {s["name"]: s["share"] for s in sources}
    pools = {split: {s["name"]: load_examples(s["dir"], split, captions, instruction, template, d.get("max_images"),
                                              64 if smoke else None, s["target"]) for s in sources}
             for split in ("train", "dev")}
    for s in sources:
        if not pools["train"][s["name"]]:
            raise SystemExit(f"no training examples under {s['dir']} (data.sources.{s['name']})")
    try:
        train_ex = mix_examples(pools["train"], shares, 64 if smoke else d.get("train_sample"), seed=int(d.get("sample_seed", 0)))
        dev_ex = mix_examples(pools["dev"], shares, 16 if smoke else d.get("max_dev"), seed=None)
    except ValueError as e:
        raise SystemExit(f"data.sources: {e}")
    for split, ex in (("train", train_ex), ("dev", dev_ex)):
        log.info("mixed %s pool: %d examples, %s", split, len(ex),
                 ", ".join(f"{s['name']} {sum(e['source'] == s['name'] for e in ex)} (target {s['target']})" for s in sources))
    return train_ex, dev_ex


def load_training_examples(cfg: dict, index_cfg: dict, data_dir: Path | None, smoke: bool) -> tuple[list[dict], list[dict]]:
    """The train and dev examples of a run: captions in, prompts built, `data.max_*` and `data.train_sample` applied.
    A mixed run (`data.sources`) builds its pools from its own directories and `data_dir` is not read."""
    captions = load_captions(index_cfg)
    instruction = rewrite_template(index_cfg, cfg["prompt"].get("variant")).format(task=cfg["prompt"]["task"]).strip()
    template = index_cfg["text_assembly"]["image_template"]
    d = cfg["data"]
    sources = data_sources(cfg)
    if sources:
        return load_mixed_examples(cfg, sources, captions, instruction, template, smoke)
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


def reward_targets_tag(cfg: dict, target: str | None = None) -> str:
    """What a targets cache is keyed by: the reward embedder, plus the target when it is not the record's answer, so a
    cache of section vectors is never read by a title run of the same embedder (`reward.targets_cache` shares caches).
    `target` is one source's target in a mixed run; without it the run's `data.target`."""
    target = target or reward_target(cfg)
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


def precompute_targets(reward, examples: list[dict], cfg: dict, run_dir: Path) -> int:
    """Embed the reward's targets for `examples`, through the run's cache; returns how many were computed now.
    A mixed run keeps one cache per source, runs/grpo/<run>/targets_<source>.npz, each tagged with that source's
    target (an earlier run's targets.npz of the same set, target and embedder can be copied there)."""
    sources = data_sources(cfg)
    r = cfg["reward"]
    if not sources:
        return reward.precompute(examples, cache=targets_cache_path(r, run_dir), tag=reward_targets_tag(cfg))
    if r.get("targets_cache"):
        raise SystemExit("reward.targets_cache names one file; a mixed run (data.sources) keeps one cache per source "
                         "under the run, runs/grpo/<run>/targets_<source>.npz")
    return sum(reward.precompute([e for e in examples if e.get("source") == s["name"]],
                                 cache=run_dir / f"targets_{s['name']}.npz", tag=reward_targets_tag(cfg, s["target"]))
               for s in sources)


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


def _train(cfg, index_cfg, smoke, resume, AutoProcessor, GRPOConfig, GRPOTrainer, Qwen3Embedder,
           callbacks=()) -> Path | None:
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_ex, dev_ex = load_training_examples(cfg, index_cfg, train_data_dir(cfg), smoke)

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
                             completion_part=r.get("completion_part") or "whole",
                             sources=[s["name"] for s in data_sources(cfg) or []])
    t0 = time.time()
    n = precompute_targets(reward, train_ex + dev_ex, cfg, run_dir)
    log.info("reward targets ready (%d computed, %.0f s); mean base cos %.3f", n, time.time() - t0,
             sum(reward.base_cos.values()) / len(reward.base_cos))

    args = GRPOConfig(output_dir=str(run_dir / "checkpoints"), run_name=cfg["run_name"],
                      **{**grpo, "model_init_kwargs": model_init_kwargs(cfg["policy"], grpo)})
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
        callbacks=list(callbacks) or None,
    )
    patch_resume_loader(trainer, full_weights=build_lora(policy) is None)
    log_gpu_layout(trainer)
    (run_dir / "config.resolved.json").write_text(json.dumps({"grpo": cfg, "smoke": smoke}, indent=2, default=str))
    log.info("training %s: %d train / %d dev examples -> %s", policy["model"], len(train_ex), len(dev_ex), run_dir)
    trainer.train(resume_from_checkpoint=resume_from(run_dir, resume) or None)
    log_gpu_peak()
    if trainer.state.global_step < trainer.state.max_steps:   # --stop-after: this job's share is done, the run is not
        log.info("step %d of %d: not merging; the next job resumes from the checkpoint", trainer.state.global_step,
                 trainer.state.max_steps)
        return None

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
