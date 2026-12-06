import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmrqr.common.config import REPO_ROOT, load_config, rewrite_template
from mmrqr.train.grpo.data import load_examples, make_example, target_text, to_dataset, wiki_title
from mmrqr.train.grpo.reward import EmbeddingReward, completion_text

CAPS = {"aaa": "a raft under a print", "bbb": "a thin brim"}
REC = {
    "id": "3dprinting-65", "site": "3dprinting.stackexchange.com", "qid": 65,
    "text": "When raft or brim?\n\nRaft\n<image 1>\n\nBrim\n<image 2>",
    "images": [{"n": 1, "path": "images/a.png", "sha1": "aaa"}, {"n": 2, "path": "images/b.png", "sha1": "bbb"}],
    "answer": {"id": 69, "text": "A raft adds adhesion; a brim is one layer.", "pm_score": 5},
}


def test_make_example_prompt_images_and_reward_columns(tmp_path):
    ex = make_example(REC, tmp_path, CAPS, "Task: answer.\n(1) ...")
    content = ex["prompt"][0]["content"]
    assert ex["prompt"][0]["role"] == "user"
    assert [c["type"] for c in content] == ["text", "image", "text", "image", "text"]
    assert content[-1]["text"] == "Task: answer.\n(1) ..."
    assert ex["images"] == [str(tmp_path / "images/a.png"), str(tmp_path / "images/b.png")]
    assert ex["original_query"] == "When raft or brim?\n\nRaft\n[Image 1: a raft under a print]\n\nBrim\n[Image 2: a thin brim]"
    assert ex["answer"] == REC["answer"]["text"] and ex["example_id"] == "3dprinting-65"


def _write_split(tmp_path, recs, split="train"):
    (tmp_path / "images").mkdir(exist_ok=True)
    for name in ("a.png", "b.png"):
        Image.new("RGB", (64, 48), "red").save(tmp_path / "images" / name)
    with open(tmp_path / f"{split}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_load_examples_filters_and_dataset_decodes_images(tmp_path):
    many = dict(REC, id="x-1", images=REC["images"] * 3)
    _write_split(tmp_path, [REC, many, dict(REC, id="x-2")])
    ex = load_examples(tmp_path, "train", CAPS, "T", max_images=4)
    assert [e["example_id"] for e in ex] == ["3dprinting-65", "x-2"]
    assert len(load_examples(tmp_path, "train", CAPS, "T", max_images=4, limit=1)) == 1
    pytest.importorskip("datasets")
    ds = to_dataset(ex)
    row = ds[0]
    assert isinstance(row["images"][0], Image.Image) and row["images"][0].size == (64, 48)
    assert row["prompt"][0]["content"][1]["type"] == "image"
    assert set(ds.column_names) == {"prompt", "images", "example_id", "original_query", "answer"}


class FakeEmbedder:
    """Bag-of-words vectors over a fixed vocabulary, L2-normalized, so cosines are easy to reason about."""

    vocab = ["raft", "brim", "adhesion", "layer", "print", "thin"]

    def _vec(self, text):
        v = np.array([text.lower().count(w) for w in self.vocab], dtype=np.float32) + 1e-6
        return v / np.linalg.norm(v)

    def encode_docs(self, texts, show_progress=True):
        return np.stack([self._vec(t) for t in texts])

    def encode_queries(self, texts, instruction, show_progress=False):
        return np.stack([self._vec(t) for t in texts])


def test_reward_is_cosine_gain_over_original_query(tmp_path):
    emb = FakeEmbedder()
    reward = EmbeddingReward(emb, "inst", score="rewrite", empty_completion_reward=-1.0)
    ex = [{"example_id": "e1", "original_query": "raft brim print", "answer": "raft adhesion brim layer"}]
    reward.precompute(ex, cache=tmp_path / "targets.npz")
    base = float(emb._vec(ex[0]["answer"]) @ emb._vec(ex[0]["original_query"]))
    assert reward.base_cos["e1"] == pytest.approx(base)

    completions = [[{"role": "assistant", "content": "raft adhesion brim layer"}],  # = the answer: max gain
                   [{"role": "assistant", "content": "thin"}],                      # unrelated: negative
                   [{"role": "assistant", "content": "   "}]]                       # empty: fixed penalty
    r = reward(completions, example_id=["e1"] * 3, original_query=[ex[0]["original_query"]] * 3, answer=[ex[0]["answer"]] * 3)
    assert r[0] == pytest.approx(1.0 - base, abs=1e-5) and r[0] > 0
    assert r[1] < 0 and r[2] == -1.0

    # cache round-trip: a fresh reward loads the targets without an embedder call
    reward2 = EmbeddingReward(emb, "inst")
    assert reward2.precompute(ex, cache=tmp_path / "targets.npz") == 0
    assert reward2.base_cos["e1"] == pytest.approx(base)


def test_cache_reads_each_array_once(tmp_path, monkeypatch):
    """`z[key]` on an NpzFile re-reads the array from disk; reading per example made the real run grow ~150 MB
    per row and OOM. Each key must be read once however many examples the cache holds."""
    emb = FakeEmbedder()
    ex = [{"example_id": f"e{i}", "original_query": "raft brim", "answer": f"raft adhesion {i}"} for i in range(50)]
    EmbeddingReward(emb, "inst").precompute(ex, cache=tmp_path / "targets.npz")

    reads = {}
    real_load = np.load

    class Counting:
        def __init__(self, z): self.z = z
        def __getitem__(self, k):
            reads[k] = reads.get(k, 0) + 1
            return self.z[k]
        def __enter__(self): return self
        def __exit__(self, *a): self.z.close()

    monkeypatch.setattr(np, "load", lambda *a, **k: Counting(real_load(*a, **k)))
    reward = EmbeddingReward(emb, "inst")
    assert reward.precompute(ex, cache=tmp_path / "targets.npz") == 0
    assert len(reward.answer_emb) == 50 and all(n == 1 for n in reads.values()), reads


def test_reward_append_mode_and_lazy_targets():
    emb = FakeEmbedder()
    reward = EmbeddingReward(emb, "inst", score="append")
    r = reward(["adhesion layer"], example_id=["new"], original_query=["raft brim"], answer=["raft adhesion brim layer"])
    appended = emb._vec("raft brim\nadhesion layer") @ emb._vec("raft adhesion brim layer")
    base = emb._vec("raft brim") @ emb._vec("raft adhesion brim layer")
    assert r[0] == pytest.approx(float(appended - base), abs=1e-5)
    assert "new" in reward.answer_emb  # computed on the fly for ids not precomputed


def test_reward_embeds_only_the_answer_part_when_asked():
    """review/ablations.md 5.3 / docs/evqa_tuning.md step 6: with reward.completion_part=answer the thinking stays out of
    the query, and a completion without a closed <answer> pair is scored as empty (the format penalty)."""
    emb = FakeEmbedder()
    kw = dict(example_id=["e1"] * 3, original_query=["raft brim"] * 3, answer=["raft adhesion brim layer"] * 3)
    whole = EmbeddingReward(emb, "inst")
    answer_only = EmbeddingReward(emb, "inst", completion_part="answer")
    completions = ["<think>print thin print</think><answer>adhesion layer</answer>", "<think>adhesion</think> no answer", "adhesion layer"]
    r = answer_only(completions, **kw)
    assert r[0] == pytest.approx(whole(["adhesion layer"], example_id=["e1"], original_query=["raft brim"], answer=["raft adhesion brim layer"])[0])
    assert r[0] != pytest.approx(whole(completions[:1], example_id=["e1"], original_query=["raft brim"], answer=["raft adhesion brim layer"])[0])
    assert r[1] == -1.0 and r[2] == -1.0                 # malformed: the empty-completion reward
    metrics = {}
    answer_only(completions, log_metric=lambda k, v: metrics.__setitem__(k, v), **kw)
    assert metrics["reward/empty_frac"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="completion_part"):
        EmbeddingReward(emb, "inst", completion_part="draft")
    for name in ("grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml"):
        assert load_config(REPO_ROOT / "configs" / name)["reward"]["completion_part"] == "whole", name


def test_think_answer_prompt_variant_asks_for_the_tags():
    index_cfg = load_config()
    v = rewrite_template(index_cfg, "think_answer")
    assert "{task}" in v and "<think>" in v and "</think>" in v and "<answer>" in v and "</answer>" in v
    assert "(1)" in v and "(2)" in v and "(3)" not in v and "draft" not in v.lower()
    assert v.format(task="Task: x").strip().startswith("Task: x\n")


def test_length_penalty_scales_from_free_tokens_to_the_cap_and_spares_empty_completions():
    emb = FakeEmbedder()
    kw = dict(example_id=["e1"] * 4, original_query=["raft brim print"] * 4, answer=["raft adhesion brim layer"] * 4)
    plain = EmbeddingReward(emb, "inst")
    shaped = EmbeddingReward(emb, "inst", length_penalty=0.05, length_free_tokens=100, max_completion_tokens=500)
    completions = ["raft adhesion brim layer"] * 3 + ["  "]
    ids = [[0] * 50, [0] * 300, [0] * 500, []]          # under the free budget, halfway, at the cap, empty
    r0 = plain(completions, completion_ids=ids, **kw)
    r1 = shaped(completions, completion_ids=ids, **kw)
    assert r1[0] == pytest.approx(r0[0])                # 50 tokens: no penalty
    assert r1[1] == pytest.approx(r0[1] - 0.025)        # (300-100)/(500-100) of 0.05
    assert r1[2] == pytest.approx(r0[2] - 0.05)         # at the cap: the full penalty
    assert r1[3] == -1.0                                # empty completions keep the fixed reward
    assert shaped(completions, **kw) == pytest.approx(r0)  # no ids passed (older TRL): no penalty
    with pytest.raises(ValueError):
        EmbeddingReward(emb, "inst", length_penalty=0.05, length_free_tokens=500, max_completion_tokens=500)


def test_length_floor_penalty_ramps_to_the_floor_and_spares_empty_completions():
    from mmrqr.train.grpo.reward import length_floor_penalty

    assert length_floor_penalty(0, 60, 0.03) == pytest.approx(0.03) and length_floor_penalty(30, 60, 0.03) == pytest.approx(0.015)
    assert length_floor_penalty(60, 60, 0.03) == 0.0 and length_floor_penalty(300, 60, 0.03) == 0.0
    assert length_floor_penalty(10, 0, 0.03) == 0.0 and length_floor_penalty(10, 60, 0.0) == 0.0      # off
    emb = FakeEmbedder()
    kw = dict(example_id=["e1"] * 5, original_query=["raft brim print"] * 5, answer=["raft adhesion brim layer"] * 5)
    plain = EmbeddingReward(emb, "inst")
    floored = EmbeddingReward(emb, "inst", length_floor_tokens=60, length_floor_penalty=0.03, max_completion_tokens=500)
    both = EmbeddingReward(emb, "inst", length_penalty=0.05, length_free_tokens=100, max_completion_tokens=500,
                           length_floor_tokens=60, length_floor_penalty=0.03)
    completions = ["raft adhesion brim layer"] * 4 + ["  "]
    ids = [[0] * 20, [0] * 60, [0] * 300, [0] * 500, []]      # under the floor, at it, in the free zone, at the cap, empty
    r0 = plain(completions, completion_ids=ids, **kw)
    r1 = floored(completions, completion_ids=ids, **kw)
    assert r1[0] == pytest.approx(r0[0] - 0.02)          # 20 of 60 tokens: two thirds of the penalty
    assert r1[1] == pytest.approx(r0[1]) and r1[2] == pytest.approx(r0[2]) and r1[3] == pytest.approx(r0[3])
    assert r1[4] == -1.0                                 # empty completions keep the fixed reward
    r2 = both(completions, completion_ids=ids, **kw)
    assert r2[0] == pytest.approx(r0[0] - 0.02) and r2[2] == pytest.approx(r0[2] - 0.025) and r2[3] == pytest.approx(r0[3] - 0.05)
    assert floored(completions, **kw) == pytest.approx(r0)   # no ids passed: no shaping
    logged = {}
    floored(completions, completion_ids=ids, log_metric=lambda k, v: logged.__setitem__(k, v), **kw)
    assert logged["reward/short_frac"] == pytest.approx(0.25) and logged["reward/length_penalty"] == pytest.approx(0.005)
    with pytest.raises(ValueError):
        EmbeddingReward(emb, "inst", length_floor_tokens=500, length_floor_penalty=0.03, max_completion_tokens=500)


def test_resume_starts_fresh_without_a_checkpoint(tmp_path):
    from mmrqr.train.grpo.run import resume_from
    assert resume_from(tmp_path, resume=False) is False
    assert resume_from(tmp_path, resume=True) is False          # nothing to resume: the HF Trainer would raise
    ckpts = tmp_path / "checkpoints"
    (ckpts / "checkpoint-50").mkdir(parents=True)
    assert resume_from(tmp_path, resume=True) is False          # a save cut before its last file: not a checkpoint
    (ckpts / "checkpoint-50" / "trainer_state.json").write_text("{}")
    assert resume_from(tmp_path, resume=True) == str(ckpts / "checkpoint-50")
    # a job killed at its time limit while saving step 100: the newest folder is skipped, by step and not by name
    (ckpts / "checkpoint-100").mkdir()
    assert resume_from(tmp_path, resume=True) == str(ckpts / "checkpoint-50")
    (ckpts / "checkpoint-100" / "trainer_state.json").write_text("{}")
    assert resume_from(tmp_path, resume=True) == str(ckpts / "checkpoint-100")
    assert resume_from(tmp_path, resume=False) is False


def test_completion_text_shapes():
    assert completion_text("plain") == "plain"
    assert completion_text([{"role": "assistant", "content": "a"}]) == "a"
    assert completion_text([{"role": "assistant", "content": [{"type": "text", "text": "b"}]}]) == "b"


# Everything the Sol config may legitimately set differently from the desktop config. Anything else that differs is
# recipe drift: on Oct 24, 2026 the first Sol run trained without run 3's length shaping because grpo_sol.yaml
# predated run 3 and nobody diffed the two files.
SOL_DIFFERENCES = {
    ("run_name",),
    ("policy", "lora"),                          # full fine-tuning
    ("grpo", "model_init_kwargs"),               # fp32 master weights
    ("grpo", "learning_rate"),                   # RQR's rate for full weights
    ("grpo", "optim"),                           # Adafactor: no Adam states next to the reference model
    ("grpo", "beta"),                            # the KL weight is tuned per run
    ("grpo", "max_steps"),
    ("grpo", "vllm_gpu_memory_utilization"),     # share of an 80 GB card
}


# Everything the E-VQA config (configs/grpo_sol_evqa.yaml, branch training-data-merge, Nov 2026) may set differently
# from the Sol config: the data, the append-scored reward and run 6's recipe (no length shaping, masked truncations),
# plus the KL weight that docs/evqa_tuning.md step 3 tunes. Anything else that differs is drift.
EVQA_DIFFERENCES = {
    ("run_name",),
    ("paths", "train_data"),
    ("reward", "score"),
    ("reward", "length_penalty"),
    ("grpo", "mask_truncated_completions"),
    ("grpo", "beta"),
}


def _config_drift(base: dict, variant: dict, allowed_keys: set) -> set:
    def flatten(d, prefix=()):
        for k, v in d.items():
            if isinstance(v, dict) and k != "model_init_kwargs":
                yield from flatten(v, prefix + (k,))
            else:
                yield prefix + (k,), v

    a, b = dict(flatten(base)), dict(flatten(variant))
    allowed = lambda k: any(k[: len(d)] == d for d in allowed_keys)   # a documented key or anything under it (lora.*)
    drift = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k) and not allowed(k)}
    drift |= {k for k in a.keys() ^ b.keys() if not allowed(k)}   # a key present in one file only, even if null
    return drift


def test_prompt_variant_no_answer_is_the_three_step_prompt_without_the_answer_step():
    """docs/evqa_tuning.md step 4: the no_answer variant keeps BRIGHT's steps (1) and (2) and drops (3). Every GRPO
    config carries prompt.variant (null), so `--set prompt.variant=no_answer` is an accepted override and an old run's
    resolved config (no such key) still compares equal on --resume."""
    index_cfg = load_config()
    base = rewrite_template(index_cfg)
    assert base == index_cfg["rewrite"]["prompt_template"] and "(3) Draft an answer." in base
    v = rewrite_template(index_cfg, "no_answer")
    assert "{task}" in v and "(1) Identify the essential problem" in v and "(2) Think step by step" in v
    assert "(3)" not in v and "answer" not in v.lower()
    assert v.format(task="Task: x").strip().startswith("Task: x\n(1)")
    assert rewrite_template(index_cfg, None) == rewrite_template(index_cfg, "") == base
    with pytest.raises(KeyError):
        rewrite_template(index_cfg, "nope")
    for name in ["grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml"]:
        cfg = load_config(REPO_ROOT / "configs" / name)
        assert "variant" in cfg["prompt"] and cfg["prompt"]["variant"] is None, name


def test_sol_config_only_differs_from_the_desktop_config_where_documented():
    """The Sol config is the desktop recipe plus the documented Sol differences; any other difference is drift."""
    desktop = load_config(REPO_ROOT / "configs" / "grpo.yaml")
    sol = load_config(REPO_ROOT / "configs" / "grpo_sol.yaml")
    drift = _config_drift(desktop, sol, SOL_DIFFERENCES)
    assert not drift, f"grpo_sol.yaml differs from grpo.yaml outside SOL_DIFFERENCES: {sorted(drift)}"


def test_evqa_config_only_differs_from_the_sol_config_where_documented():
    """The E-VQA config is run 6's Sol recipe plus the data, the append reward and the documented recipe switches."""
    sol = load_config(REPO_ROOT / "configs" / "grpo_sol.yaml")
    evqa = load_config(REPO_ROOT / "configs" / "grpo_sol_evqa.yaml")
    drift = _config_drift(sol, evqa, EVQA_DIFFERENCES)
    assert not drift, f"grpo_sol_evqa.yaml differs from grpo_sol.yaml outside EVQA_DIFFERENCES: {sorted(drift)}"
    assert evqa["paths"]["train_data"].name == "evqa" and evqa["reward"]["score"] == "append"   # paths resolve to absolute
    assert evqa["reward"]["length_penalty"] == 0 and evqa["grpo"]["mask_truncated_completions"] is True


@pytest.mark.parametrize("name", ["grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml", "grpo_sol_mix.yaml"])
def test_grpo_yaml_matches_trl_and_peft_field_names(name):
    """Every key under grpo: must be a real GRPOConfig field; the LoRA regex must compile."""
    trl = pytest.importorskip("trl")
    peft = pytest.importorskip("peft")
    import re

    cfg = load_config(REPO_ROOT / "configs" / name)
    # On a machine without a GPU (a Sol login node) the validator rejects bf16 unless told the run is on CPU;
    # the field-name check is the same either way.
    import torch

    no_gpu = {} if torch.cuda.is_available() else {"use_cpu": True}
    args = trl.GRPOConfig(output_dir="/tmp/x", **cfg["grpo"], **no_gpu)
    assert args.num_generations == 16 and args.max_completion_length == 500
    assert args.beta == cfg["grpo"]["beta"] > 0  # the KL weight is tuned per run; it must still reach GRPOConfig
    assert "dtype" in args.model_init_kwargs  # TRL loads a model given by name in fp32 otherwise
    eff = args.per_device_train_batch_size * args.steps_per_generation
    assert eff % args.num_generations == 0, "effective batch must be a multiple of num_generations"
    assert args.per_device_train_batch_size * args.gradient_accumulation_steps == eff, "one optimizer step = one generation batch"
    from mmrqr.train.grpo.run import build_lora
    lora = cfg["policy"].get("lora")
    if not lora:
        assert build_lora(cfg["policy"]) is None  # full fine-tuning (Sol)
        assert args.model_init_kwargs["dtype"] == "float32", "full FT at lr 1e-6 needs fp32 master weights"
        return
    pat = re.compile(lora["target_modules"])
    assert pat.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert not pat.fullmatch("model.visual.blocks.3.mlp.gate_proj")
    peft.LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], target_modules=lora["target_modules"], task_type="CAUSAL_LM")
    from mmrqr.train.grpo.run import smoke_overrides
    s = smoke_overrides(cfg["grpo"])
    assert s["per_device_train_batch_size"] * s["steps_per_generation"] % s["num_generations"] == 0


def test_vllm_engine_gets_the_processor_budget_and_image_limit(monkeypatch):
    """TRL builds the colocated engine with fixed kwargs; our wrapper adds the pixel budget and image limit."""
    pytest.importorskip("trl")
    import trl.generation.vllm_generation as vg

    from mmrqr.train.grpo.run import patch_vllm_engine, vllm_engine_kwargs

    cfg = {"policy": {"max_pixels": 1003520}, "data": {"max_images": 4}}
    assert vllm_engine_kwargs(cfg) == {"mm_processor_kwargs": {"max_pixels": 1003520}, "limit_mm_per_prompt": {"image": 4}}
    assert vllm_engine_kwargs({"policy": {}, "data": {}}) == {}

    calls = []
    monkeypatch.setattr(vg, "LLM", lambda **kw: calls.append(kw))
    patch_vllm_engine(vllm_engine_kwargs(cfg))
    patch_vllm_engine(vllm_engine_kwargs(cfg))  # idempotent: wraps the original once, not the wrapper
    vg.LLM(model="m", gpu_memory_utilization=0.35)
    assert calls == [{"model": "m", "gpu_memory_utilization": 0.35, "mm_processor_kwargs": {"max_pixels": 1003520},
                      "limit_mm_per_prompt": {"image": 4}}]
    assert not hasattr(vg.LLM._mmrqr_original, "_mmrqr_original")  # the original, not a stacked wrapper


def test_policy_processor_pads_on_the_left_like_the_trainer():
    from mmrqr.train.grpo.run import load_processor

    class Tok:
        padding_side = "right"

    class Proc:
        def __init__(self):
            self.tokenizer = Tok()

    calls = []

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model, **kw):
            calls.append((model, kw))
            return Proc()
    proc = load_processor(AutoProcessor, {"model": "m", "max_pixels": 1000})
    assert calls == [("m", {"max_pixels": 1000, "padding_side": "left", "truncation_side": "left"})]
    assert proc.tokenizer.padding_side == "left"


def test_set_override_exponent_numbers_are_floats():
    """`--set grpo.learning_rate=5e-6` must give a float: PyYAML alone reads `5e-6` as a string (run 8, Oct 25, 2026)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("train02", REPO_ROOT / "scripts" / "grpo" / "02_train.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.parse_override_value("5e-6") == 5e-6 and isinstance(mod.parse_override_value("5e-6"), float)
    assert mod.parse_override_value("1e-6") == 1e-6 and mod.parse_override_value("2.0e-5") == 2e-5
    assert mod.parse_override_value("600") == 600 and isinstance(mod.parse_override_value("600"), int)
    assert mod.parse_override_value("null") is None and mod.parse_override_value("append") == "append"
    assert mod.parse_override_value("true") is True
    cfg = {"grpo": {"learning_rate": 1e-6, "seed": 0}}
    mod.apply_overrides(cfg, ["grpo.learning_rate=5e-6", "grpo.seed=1"])
    assert cfg["grpo"] == {"learning_rate": 5e-6, "seed": 1}


@pytest.mark.parametrize("name", ["grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml", "grpo_sol_mix.yaml"])
def test_smoke_budget_is_compatible_with_the_length_penalty(name):
    """`--smoke` shrinks max_completion_length to 64 while the configs set length_free_tokens 128; the reward refuses
    free >= budget, so run.py scales the free zone down (the retrieval smoke on Sol died on this, Oct 25, 2026)."""
    from mmrqr.train.grpo.run import smoke_overrides

    cfg = load_config(REPO_ROOT / "configs" / name)
    g = smoke_overrides(cfg["grpo"])
    free = cfg["reward"].get("length_free_tokens", 0)
    if free >= g["max_completion_length"]:
        free = g["max_completion_length"] // 4
    floor = cfg["reward"].get("length_floor_tokens", 0) or 0
    if floor >= g["max_completion_length"]:
        floor = g["max_completion_length"] // 4
    EmbeddingReward(FakeEmbedder(), "inst", length_penalty=cfg["reward"].get("length_penalty", 0.0),
                    length_free_tokens=free, max_completion_tokens=g["max_completion_length"],
                    length_floor_tokens=floor, length_floor_penalty=cfg["reward"].get("length_floor_penalty", 0.0) or 0.0)  # must not raise


def test_smoke_overrides_keep_explicitly_set_keys():
    from mmrqr.train.grpo.run import smoke_overrides

    g = smoke_overrides({"max_steps": 300, "num_generations": 16, "beta": 0.008}, keep={"max_steps"})
    assert g["max_steps"] == 300 and g["num_generations"] == 4 and g["beta"] == 0.008


def test_set_override_keeps_yaml_surprises_as_strings():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train02b", REPO_ROOT / "scripts" / "grpo" / "02_train.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.parse_override_value("no") == "no" and mod.parse_override_value("off") == "off"   # eval_strategy=no
    assert mod.parse_override_value("Task: a=b") == "Task: a=b"                                   # not a dict
    assert mod.parse_override_value("true") is True and mod.parse_override_value("false") is False
    assert mod.parse_override_value("recall@5") == "recall@5"
    cfg = {"grpo": {"max_steps": 300}}
    mod.apply_overrides(cfg, ["grpo.max_steps=10"])
    assert cfg["_set_keys"] == {"grpo": ["max_steps"]}


def test_resume_refuses_changed_settings(tmp_path):
    import importlib.util, json
    spec = importlib.util.spec_from_file_location("train02c", REPO_ROOT / "scripts" / "grpo" / "02_train.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    resolved = tmp_path / "config.resolved.json"
    cfg = {"run_name": "r", "paths": {"x": "/a"}, "grpo": {"learning_rate": 1e-6, "max_steps": 300}, "reward": {"score": "rewrite"}}
    resolved.write_text(json.dumps({"grpo": cfg, "smoke": False}))    # the shape run.py writes (the bare config also passes)
    mod.refuse_changed_settings_on_resume(dict(cfg, paths={"x": "/elsewhere"}), resolved)          # paths may differ
    mod.refuse_changed_settings_on_resume({**cfg, "grpo": {"learning_rate": 1e-6, "max_steps": 600}}, resolved)  # allowed
    mod.refuse_changed_settings_on_resume({**cfg, "run_name": "r_s600"}, resolved)                   # a continuation's new name
    # a knob the config gained after the checkpoint passes while it is off (run 30 was refused over the floor keys at 0)
    mod.refuse_changed_settings_on_resume({**cfg, "reward": {"score": "rewrite", "length_floor_tokens": 0, "length_floor_penalty": 0.0}}, resolved)
    with pytest.raises(SystemExit):
        mod.refuse_changed_settings_on_resume({**cfg, "reward": {"score": "rewrite", "length_floor_tokens": 60}}, resolved)
    resolved.write_text(json.dumps(cfg))
    mod.refuse_changed_settings_on_resume({**cfg, "grpo": {"learning_rate": 1e-6, "max_steps": 600}}, resolved)
    resolved.write_text(json.dumps({"grpo": cfg, "smoke": False}))
    with pytest.raises(SystemExit):
        mod.refuse_changed_settings_on_resume({**cfg, "grpo": {"learning_rate": 5e-6, "max_steps": 300}}, resolved)
    with pytest.raises(SystemExit):
        mod.refuse_changed_settings_on_resume({**cfg, "reward": {"score": "append"}}, resolved)


def test_full_weight_resume_loads_through_from_pretrained_and_refuses_a_partial_match(tmp_path):
    """Run 30 (Nov 9, 2026): the Trainer's own resume loader matched no key of a Qwen2.5-VL checkpoint and trained the
    base model; a full-weight resume goes through from_pretrained and copies every tensor, or stops."""
    from types import SimpleNamespace
    from mmrqr.train.grpo.run import copy_weights, patch_resume_loader

    class Saved:
        def __init__(self, keys): self.keys = keys
        def state_dict(self): return {k: k for k in self.keys}

    class Model:
        loaded_from = None
        keys = ("model.language_model.layers.0.w", "model.visual.blocks.0.w", "lm_head.weight")
        def __init__(self): self.copied = None
        def parameters(self): yield SimpleNamespace(dtype="float32")
        @classmethod
        def from_pretrained(cls, path, dtype, device_map):
            cls.loaded_from = (path, dtype, device_map)
            return Saved(cls.keys)
        def load_state_dict(self, state, strict):
            assert strict is False
            self.copied = dict(state)
            missing = [k for k in self.keys if k not in state]
            unexpected = [k for k in state if k not in self.keys]
            return SimpleNamespace(missing_keys=missing, unexpected_keys=unexpected)

    model = Model()
    assert copy_weights(model, Saved(Model.keys)) == 3
    with pytest.raises(RuntimeError, match="1 missing"):
        copy_weights(model, Saved(Model.keys[:2]))
    with pytest.raises(RuntimeError, match="1 unexpected"):             # the Trainer's loader: the saved names
        copy_weights(model, Saved(Model.keys + ("visual.blocks.0.w",)))

    trainer = SimpleNamespace(model=model, _load_from_checkpoint="hf")
    patch_resume_loader(trainer, full_weights=False)                     # LoRA keeps the Trainer's loader
    assert trainer._load_from_checkpoint == "hf"
    patch_resume_loader(trainer, full_weights=True)
    trainer._load_from_checkpoint(tmp_path / "checkpoint-300")
    assert Model.loaded_from == (str(tmp_path / "checkpoint-300"), "float32", "cpu")
    assert set(model.copied) == set(Model.keys)


def test_train_sample_is_a_fixed_subset_regardless_of_input_order():
    from mmrqr.train.grpo.data import sample_examples

    ex = [{"example_id": f"e{i:03d}", "answer": "a", "original_query": "q"} for i in range(50)]
    a = sample_examples(ex, 10, seed=0)
    b = sample_examples(list(reversed(ex)), 10, seed=0)          # file order differs between machines: same sample
    assert [e["example_id"] for e in a] == [e["example_id"] for e in b]
    assert len(a) == 10 and len({e["example_id"] for e in a}) == 10
    assert sample_examples(ex, None) is ex and sample_examples(ex, 500) is ex   # no cap, or a cap above the pool
    assert [e["example_id"] for e in sample_examples(ex, 10, seed=1)] != [e["example_id"] for e in a]


def test_targets_cache_is_per_run_unless_shared(tmp_path):
    from mmrqr.train.grpo.run import targets_cache_path

    assert targets_cache_path({}, tmp_path / "run") == tmp_path / "run" / "targets.npz"
    assert targets_cache_path({"targets_cache": None}, tmp_path / "run") == tmp_path / "run" / "targets.npz"
    assert targets_cache_path({"targets_cache": "artifacts/reward_targets/x.npz"}, tmp_path) == REPO_ROOT / "artifacts/reward_targets/x.npz"
    assert targets_cache_path({"targets_cache": str(tmp_path / "x.npz")}, tmp_path / "run") == tmp_path / "x.npz"


def test_targets_cache_refuses_another_embedders_vectors(tmp_path):
    ex = [{"example_id": "e1", "original_query": "raft brim print", "answer": "raft adhesion brim layer"}]
    cache = tmp_path / "targets.npz"
    EmbeddingReward(FakeEmbedder(), "inst").precompute(ex, cache=cache, tag="Qwen/Qwen3-Embedding-0.6B")
    with np.load(cache) as z:
        assert str(z["embedder"]) == "Qwen/Qwen3-Embedding-0.6B"
    same = EmbeddingReward(FakeEmbedder(), "inst")
    assert same.precompute(ex, cache=cache, tag="Qwen/Qwen3-Embedding-0.6B") == 0   # loaded, nothing computed
    with pytest.raises(ValueError, match="Qwen3-Embedding-0.6B"):
        EmbeddingReward(FakeEmbedder(), "inst").precompute(ex, cache=cache, tag="Qwen/Qwen3-Embedding-8B")
    assert EmbeddingReward(FakeEmbedder(), "inst").precompute(ex, cache=cache) == 0  # untagged readers still load it


def test_both_configs_declare_the_shared_reward_keys():
    for name in ("grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml"):
        cfg = load_config(REPO_ROOT / "configs" / name)
        assert cfg["data"]["train_sample"] is None and cfg["reward"]["device"] is None and cfg["reward"]["targets_cache"] is None
        assert cfg["data"]["target"] == "section", name   # so `--set data.target=title` is an accepted override


EVQA_REC = {
    "id": "evqa-EVQA_100", "source": "evqa", "split": "dev",
    "text": "<image 1> What does this reptile eat?",
    "images": [{"n": 1, "path": "images/c1a2.jpg", "sha1": "aaa"}],
    "answer": {"id": "WikiWeb_Crotalus pyrrhus_6", "text": "The diet consists mostly of small mammals."},
    "gold_answer": "small mammals", "question_type": "templated",
}


def test_reward_target_is_the_section_the_title_or_both():
    """docs/evqa_tuning.md step 5: the gold id of an E-VQA record names the Wikipedia article, so the reward can pay
    closeness to the title (naming the entity) instead of to the section (answer-shaped text)."""
    assert wiki_title("WikiWeb_Crotalus pyrrhus_6") == "Crotalus pyrrhus"
    assert wiki_title("WikiWeb_Boeing 747_8_12") == "Boeing 747_8"           # the last _<n> is the section number
    with pytest.raises(ValueError, match="Wikipedia title"):
        wiki_title(69)                                                       # a StackExchange answer id
    a = EVQA_REC["answer"]
    assert target_text(a) == target_text(a, "section") == a["text"]
    assert target_text(a, "title") == "Crotalus pyrrhus"
    assert target_text(a, "title_section") == "Crotalus pyrrhus\n\nThe diet consists mostly of small mammals."
    with pytest.raises(ValueError, match="data.target"):
        target_text(a, "lead")
    with pytest.raises(ValueError, match="E-VQA"):
        target_text(REC["answer"], "title")
    ex = make_example(EVQA_REC, Path("/d"), CAPS, "T", target="title")
    assert ex["answer"] == "Crotalus pyrrhus" and ex["example_id"] == "evqa-EVQA_100"
    assert ex["original_query"] == "[Image 1: a raft under a print] What does this reptile eat?"   # the query is unchanged
    assert make_example(EVQA_REC, Path("/d"), CAPS, "T")["answer"] == a["text"]                   # default: the section


def test_load_examples_passes_the_target_through(tmp_path):
    rec = dict(EVQA_REC, images=[{"n": 1, "path": "images/a.png", "sha1": "aaa"}])
    _write_split(tmp_path, [rec])
    assert load_examples(tmp_path, "train", CAPS, "T", target="title_section")[0]["answer"].startswith("Crotalus pyrrhus\n\n")
    assert load_examples(tmp_path, "train", CAPS, "T")[0]["answer"] == rec["answer"]["text"]


def test_targets_cache_tag_names_the_target_when_it_is_not_the_section():
    """A shared `reward.targets_cache` written with section vectors must be refused by a title run of the same embedder."""
    from mmrqr.train.grpo.run import reward_target, reward_targets_tag

    assert reward_targets_tag({"data": {"target": "section"}, "reward": {"embedder": "E"}}) == "E"
    assert reward_targets_tag({"data": {}, "reward": {"embedder": "E"}}) == "E"                  # an old resolved config
    assert reward_targets_tag({"data": {"target": None}, "reward": {"embedder": "E"}}) == "E"
    assert reward_targets_tag({"data": {"target": "title"}, "reward": {"embedder": "E"}}) == "E target=title"
    assert reward_target({"data": {"target": "title_section"}}) == "title_section"
    with pytest.raises(SystemExit, match="data.target"):
        reward_target({"data": {"target": "lead"}})


# ---------------------------------------------------------------- mixed training sets (data.sources; runs 34 and 35)

# Everything the mixed config (configs/grpo_sol_mix.yaml, branch mixed-data, Nov 2026) may set differently from the
# E-VQA config: the data (two sources instead of one directory) and the KL weight runs 28 and 29 passed with --set.
MIX_DIFFERENCES = {("run_name",), ("paths", "train_data"), ("data", "sources"), ("grpo", "beta")}

MIX_EVQA_REC = {"id": "evqa-EVQA_1", "text": "<image 1> What does this snake eat?",
            "images": [{"n": 1, "path": "images/a.png", "sha1": "aaa"}],
            "answer": {"id": "WikiWeb_Crotalus pyrrhus_6", "text": "It eats small mammals."}}


def _pool(prefix, n):
    return [{"example_id": f"{prefix}-{i:03d}", "original_query": "q", "answer": "a"} for i in range(n)]


def test_mix_counts_takes_the_largest_pool_the_shares_allow():
    from mmrqr.train.grpo.data import mix_counts

    half = {"stackexchange": 0.5, "evqa": 0.5}
    assert mix_counts({"stackexchange": 70548, "evqa": 7000}, half) == {"stackexchange": 7000, "evqa": 7000}
    assert mix_counts({"stackexchange": 70548, "evqa": 7000}, half, size=600) == {"stackexchange": 300, "evqa": 300}
    assert mix_counts({"stackexchange": 100, "evqa": 30}, {"stackexchange": 0.75, "evqa": 0.25}) == {"stackexchange": 90, "evqa": 30}
    with pytest.raises(ValueError, match="more examples than a source has"):
        mix_counts({"stackexchange": 100, "evqa": 30}, half, size=100)        # 50 wanted from a set of 30
    with pytest.raises(ValueError, match="sum to 1"):
        mix_counts({"stackexchange": 100, "evqa": 30}, {"stackexchange": 0.5, "evqa": 0.4})
    with pytest.raises(ValueError, match="sum to 1"):
        mix_counts({"stackexchange": 100, "evqa": 30}, {"stackexchange": 1.0, "evqa": 0.0})
    with pytest.raises(ValueError, match="different sets"):
        mix_counts({"stackexchange": 100}, half)


def test_mix_examples_holds_the_ratio_tags_the_source_and_is_the_same_on_every_machine():
    from mmrqr.train.grpo.data import mix_examples

    se, ev = _pool("se", 200), _pool("evqa", 20)
    half = {"stackexchange": 0.5, "evqa": 0.5}
    mixed = mix_examples({"stackexchange": se, "evqa": ev}, half, seed=0)
    by = {name: [e["example_id"] for e in mixed if e["source"] == name] for name in half}
    assert len(mixed) == 40 and len(by["stackexchange"]) == 20 and len(by["evqa"]) == 20      # not 200 : 20
    assert set(by["evqa"]) == {e["example_id"] for e in ev}                                   # the scarce set whole
    assert "source" not in se[0]                                                              # the pools are not modified
    again = mix_examples({"stackexchange": list(reversed(se)), "evqa": ev}, half, seed=0)     # file order differs: same sample
    assert sorted(e["example_id"] for e in again) == sorted(e["example_id"] for e in mixed)
    other = mix_examples({"stackexchange": se, "evqa": ev}, half, seed=1)
    assert {e["example_id"] for e in other if e["source"] == "stackexchange"} != set(by["stackexchange"])
    quarter = mix_examples({"stackexchange": se, "evqa": ev}, {"stackexchange": 0.75, "evqa": 0.25}, size=40, seed=0)
    assert sum(e["source"] == "evqa" for e in quarter) == 10 and len(quarter) == 40
    dev = mix_examples({"stackexchange": se, "evqa": ev}, half, size=16, seed=None)           # the dev rule: the first ones
    assert [e["example_id"] for e in dev] == [f"se-{i:03d}" for i in range(8)] + [f"evqa-{i:03d}" for i in range(8)]
    with pytest.raises(ValueError, match="in both stackexchange and evqa"):
        mix_examples({"stackexchange": se, "evqa": se[:20]}, half, seed=None)


def test_precompute_writes_each_cache_with_its_own_ids_only(tmp_path):
    """A mixed run calls precompute once per source; the second source's cache must not take in the first one's rows
    (it carries another tag: a title_section cache with section vectors in it would poison the next run that reads it)."""
    se = [{"example_id": f"se-{i}", "original_query": "raft brim", "answer": f"raft adhesion {i}"} for i in range(3)]
    ev = [{"example_id": f"evqa-{i}", "original_query": "brim", "answer": f"layer thin {i}"} for i in range(2)]
    reward = EmbeddingReward(FakeEmbedder(), "inst")
    assert reward.precompute(se, cache=tmp_path / "targets_stackexchange.npz", tag="E") == 3
    assert reward.precompute(ev, cache=tmp_path / "targets_evqa.npz", tag="E target=title_section") == 2
    assert sorted(np.load(tmp_path / "targets_stackexchange.npz")["ids"]) == ["se-0", "se-1", "se-2"]
    assert sorted(np.load(tmp_path / "targets_evqa.npz")["ids"]) == ["evqa-0", "evqa-1"]
    # a cache that already holds some ids keeps them and gains the new ones, still without the other source's
    more = ev + [{"example_id": "evqa-9", "original_query": "brim", "answer": "print"}]
    fresh = EmbeddingReward(FakeEmbedder(), "inst")
    assert fresh.precompute(se, cache=tmp_path / "targets_stackexchange.npz", tag="E") == 0
    assert fresh.precompute(more, cache=tmp_path / "targets_evqa.npz", tag="E target=title_section") == 1
    assert sorted(np.load(tmp_path / "targets_evqa.npz")["ids"]) == ["evqa-0", "evqa-1", "evqa-9"]
    assert len(fresh.answer_emb) == 6


def test_reward_logs_per_source_share_mean_and_length():
    emb = FakeEmbedder()
    reward = EmbeddingReward(emb, "inst", sources=["stackexchange", "evqa"])
    logged = {}
    cols = dict(example_id=["s", "s", "e", "e"], original_query=["raft brim"] * 4, answer=["raft adhesion brim layer"] * 4,
                source=["stackexchange", "stackexchange", "evqa", "evqa"], completion_ids=[[1] * 10, [1] * 30, [1] * 4, [1] * 6],
                log_metric=lambda k, v: logged.setdefault(k, []).append(v))
    r = reward(["raft adhesion brim layer", "thin", "adhesion", "layer"], **cols)
    assert logged["reward/stackexchange_frac"] == [0.5] and logged["reward/evqa_frac"] == [0.5]
    assert logged["reward/stackexchange"] == [pytest.approx((r[0] + r[1]) / 2)] and logged["reward/evqa"] == [pytest.approx((r[2] + r[3]) / 2)]
    assert logged["reward/stackexchange_tokens"] == [20.0] and logged["reward/evqa_tokens"] == [5.0]
    # a batch from one source: the other's share is logged as 0 (so the mean share is right), its means are not logged
    logged.clear()
    reward(["thin", "layer"], **{**cols, "example_id": ["e", "e"], "original_query": ["raft brim"] * 2, "answer": ["raft adhesion brim layer"] * 2,
                                 "source": ["evqa", "evqa"], "completion_ids": [[1] * 4, [1] * 6]})
    assert logged["reward/stackexchange_frac"] == [0.0] and logged["reward/evqa_frac"] == [1.0]
    assert "reward/stackexchange" not in logged and "reward/stackexchange_tokens" not in logged
    # a run on one training set passes no source column and logs none of this
    logged.clear()
    EmbeddingReward(emb, "inst")(["thin"], example_id=["s"], original_query=["raft brim"], answer=["raft adhesion brim layer"],
                                 log_metric=lambda k, v: logged.setdefault(k, []).append(v))
    assert not any("stackexchange" in k or "evqa" in k for k in logged)


def _mixed_cfg(tmp_path, **data):
    return {"paths": {}, "prompt": {"task": "T", "variant": None}, "reward": {"embedder": "E", "targets_cache": None},
            "data": {"max_images": 4, "max_train": None, "max_dev": 4, "train_sample": None, "target": "section",
                     "sources": {"stackexchange": {"dir": str(tmp_path / "se"), "target": "section", "share": 0.5},
                                 "evqa": {"dir": str(tmp_path / "evqa"), "target": "title_section", "share": 0.5}}, **data}}


def _write_mixed_sets(tmp_path, n_se=12, n_evqa=4):
    for name, base, n in (("se", REC, n_se), ("evqa", MIX_EVQA_REC, n_evqa)):
        (tmp_path / name).mkdir()
        for split in ("train", "dev"):
            _write_split(tmp_path / name, [{**base, "id": f"{name}-{split}-{i:02d}"} for i in range(n)], split)


def test_mixed_run_loads_both_sets_at_the_configured_shares_with_each_sets_target(tmp_path, monkeypatch):
    from mmrqr.train.grpo import run

    _write_mixed_sets(tmp_path)
    monkeypatch.setattr(run, "load_captions", lambda index_cfg: CAPS)
    cfg = _mixed_cfg(tmp_path)
    sources = run.data_sources(cfg)
    assert [(s["name"], s["target"], s["share"]) for s in sources] == [("stackexchange", "section", 0.5), ("evqa", "title_section", 0.5)]
    assert sources[1]["dir"] == tmp_path / "evqa" and run.train_data_dir(cfg) is None
    train, dev = run.load_training_examples(cfg, load_config(None), None, smoke=False)
    assert len(train) == 8 and sum(e["source"] == "evqa" for e in train) == 4          # all 4 of E-VQA, 4 of the 12 others
    assert len(dev) == 4 and [e["source"] for e in dev] == ["stackexchange"] * 2 + ["evqa"] * 2
    for e in train + dev:                                                              # each set against its own target
        if e["source"] == "evqa":
            assert e["answer"] == "Crotalus pyrrhus\n\nIt eats small mammals." and e["images"][0].startswith(str(tmp_path / "evqa"))
        else:
            assert e["answer"] == REC["answer"]["text"] and e["images"][0].startswith(str(tmp_path / "se"))
    # the pool size is data.train_sample; a size a set cannot fill, or data.max_train, is refused
    small, _ = run.load_training_examples(_mixed_cfg(tmp_path, train_sample=4), load_config(None), None, smoke=False)
    assert len(small) == 4 and sum(e["source"] == "evqa" for e in small) == 2
    with pytest.raises(SystemExit, match="more examples than a source has"):
        run.load_training_examples(_mixed_cfg(tmp_path, train_sample=20), load_config(None), None, smoke=False)
    with pytest.raises(SystemExit, match="max_train"):
        run.load_training_examples(_mixed_cfg(tmp_path, max_train=6), load_config(None), None, smoke=False)


def test_mixed_pool_is_one_dataset_with_a_source_column(tmp_path, monkeypatch):
    """The two record layouts make one `datasets.Dataset` (prompts with one and with two image slots side by side),
    with `source` as a column, so TRL hands it to the reward with the other columns."""
    pytest.importorskip("datasets")
    from mmrqr.train.grpo import run

    _write_mixed_sets(tmp_path)
    monkeypatch.setattr(run, "load_captions", lambda index_cfg: CAPS)
    train, _ = run.load_training_examples(_mixed_cfg(tmp_path), load_config(None), None, smoke=False)
    ds = to_dataset(train)
    assert len(ds) == 8 and sorted(set(ds["source"])) == ["evqa", "stackexchange"]
    row = next(r for r in ds if r["source"] == "evqa")
    assert len(row["images"]) == 1 and row["images"][0].size == (64, 48) and row["answer"].startswith("Crotalus pyrrhus")


def test_mixed_run_keeps_one_targets_cache_per_source_tagged_with_its_target(tmp_path, monkeypatch):
    from mmrqr.train.grpo import run

    _write_mixed_sets(tmp_path)
    monkeypatch.setattr(run, "load_captions", lambda index_cfg: CAPS)
    cfg = _mixed_cfg(tmp_path)
    train, dev = run.load_training_examples(cfg, load_config(None), None, smoke=False)
    run_dir = tmp_path / "run"
    reward = EmbeddingReward(FakeEmbedder(), "inst")
    assert run.precompute_targets(reward, train + dev, cfg, run_dir) == 12
    se, ev = np.load(run_dir / "targets_stackexchange.npz"), np.load(run_dir / "targets_evqa.npz")
    assert all(i.startswith("se-") for i in se["ids"]) and len(se["ids"]) == 6 and str(se["embedder"]) == "E"
    assert all(i.startswith("evqa-") for i in ev["ids"]) and len(ev["ids"]) == 6 and str(ev["embedder"]) == "E target=title_section"
    assert run.precompute_targets(EmbeddingReward(FakeEmbedder(), "inst"), train + dev, cfg, run_dir) == 0   # a restart loads both
    with pytest.raises(SystemExit, match="one cache per source"):
        run.precompute_targets(reward, train, {**cfg, "reward": {"embedder": "E", "targets_cache": "x.npz"}}, run_dir)
    # a run on one set is unchanged: its single cache, the run's tag
    single = {"data": {"target": "section"}, "reward": {"embedder": "E"}}
    ex = [{"example_id": "e1", "original_query": "raft", "answer": "brim"}]
    assert run.precompute_targets(EmbeddingReward(FakeEmbedder(), "inst"), ex, single, run_dir) == 1
    assert list(np.load(run_dir / "targets.npz")["ids"]) == ["e1"]


def test_data_sources_refuses_what_it_cannot_run():
    from mmrqr.train.grpo.run import data_sources

    assert data_sources({"data": {}}) is None and data_sources({"data": {"sources": None}}) is None
    one = {"evqa": {"dir": "data/evqa", "target": "title_section", "share": 1.0}}
    with pytest.raises(SystemExit, match="at least two"):
        data_sources({"data": {"sources": one}})
    with pytest.raises(SystemExit, match="target must be one of"):
        data_sources({"data": {"sources": {**one, "se": {"dir": "data/stackexchange", "target": "lead", "share": 0.5}}}})
    with pytest.raises(SystemExit, match="not a usable name"):
        data_sources({"data": {"sources": {**one, "Stack Exchange": {"dir": "data/stackexchange", "share": 0.5}}}})
    rel = data_sources({"data": {"sources": {**one, "se": {"dir": "data/stackexchange", "share": 0.5}}}})
    assert rel[1]["dir"] == REPO_ROOT / "data/stackexchange" and rel[1]["target"] == "section"   # relative to the repo root


def test_mix_config_is_runs_28_and_29_recipe_on_the_two_sets():
    """configs/grpo_sol_mix.yaml is the E-VQA config as runs 28 and 29 ran it, with the data changed to the 50/50 mix."""
    from mmrqr.train.grpo.run import data_sources

    evqa = load_config(REPO_ROOT / "configs" / "grpo_sol_evqa.yaml")
    mix = load_config(REPO_ROOT / "configs" / "grpo_sol_mix.yaml")
    drift = _config_drift(evqa, mix, MIX_DIFFERENCES)
    assert not drift, f"grpo_sol_mix.yaml differs from grpo_sol_evqa.yaml outside MIX_DIFFERENCES: {sorted(drift)}"
    assert "train_data" not in mix["paths"] and mix["grpo"]["beta"] == 0.04 and mix["reward"]["score"] == "append"
    assert [(s["name"], s["dir"], s["target"], s["share"]) for s in data_sources(mix)] == [
        ("stackexchange", REPO_ROOT / "data/stackexchange", "section", 0.5), ("evqa", REPO_ROOT / "data/evqa", "title_section", 0.5)]
    assert mix["data"]["max_train"] is None and mix["data"]["train_sample"] is None    # the largest pool: all of E-VQA


# Everything the 7B config (configs/grpo_sol_7b_mix.yaml, branch 7b-run, Nov 2026) may set differently from the mixed
# config of runs 34 and 35: the policy, the LoRA and its three settings (configs/grpo.yaml's), vLLM's share of the card.
SEVEN_B_DIFFERENCES = {
    ("run_name",),
    ("policy", "model"),
    ("policy", "lora"),
    ("grpo", "model_init_kwargs"),
    ("grpo", "learning_rate"),
    ("grpo", "optim"),
    ("grpo", "vllm_gpu_memory_utilization"),
}


def test_7b_config_is_the_mixed_recipe_with_the_desktop_lora_on_the_7b():
    """configs/grpo_sol_7b_mix.yaml is runs 34 and 35's recipe and data with the 7B as the policy, trained through the
    LoRA of configs/grpo.yaml (the adapter, its learning rate, bf16 base, the default optimizer), for 300 steps."""
    from mmrqr.train.grpo.run import data_sources

    mix = load_config(REPO_ROOT / "configs" / "grpo_sol_mix.yaml")
    big = load_config(REPO_ROOT / "configs" / "grpo_sol_7b_mix.yaml")
    desktop = load_config(REPO_ROOT / "configs" / "grpo.yaml")
    drift = _config_drift(mix, big, SEVEN_B_DIFFERENCES)
    assert not drift, f"grpo_sol_7b_mix.yaml differs from grpo_sol_mix.yaml outside SEVEN_B_DIFFERENCES: {sorted(drift)}"
    assert big["policy"]["model"] == "Qwen/Qwen2.5-VL-7B-Instruct" and big["policy"]["lora"] == desktop["policy"]["lora"]
    for key in ("model_init_kwargs", "learning_rate"):
        assert big["grpo"][key] == desktop["grpo"][key], key
    assert "optim" not in big["grpo"] and "optim" not in desktop["grpo"]      # AdamW, the trainer's default
    assert big["grpo"]["max_steps"] == 300 and big["grpo"]["beta"] == 0.04 and big["reward"]["score"] == "append"
    assert [(s["name"], s["target"], s["share"]) for s in data_sources(big)] == [
        ("stackexchange", "section", 0.5), ("evqa", "title_section", 0.5)]


# Everything the full-weight 7B config (configs/grpo_sol_7b_full_mix.yaml) may set differently from the mixed config
# of runs 34 and 35: the policy, its split over two cards, the reward embedder's card, vLLM's share of the first card.
SEVEN_B_FULL_DIFFERENCES = {
    ("run_name",),
    ("policy", "model"),
    ("policy", "max_memory"),
    ("reward", "device"),
    ("grpo", "vllm_gpu_memory_utilization"),
}


def test_7b_full_config_is_the_mixed_recipe_with_every_weight_of_the_7b_over_two_cards():
    """configs/grpo_sol_7b_full_mix.yaml is runs 34 and 35's recipe unchanged (full fine-tuning, fp32, Adafactor at
    1e-6, KL 0.04, 300 steps) with the 7B as the policy, its layers split over two cards, the embedder on the second."""
    from mmrqr.train.grpo.run import build_lora, model_init_kwargs

    mix = load_config(REPO_ROOT / "configs" / "grpo_sol_mix.yaml")
    big = load_config(REPO_ROOT / "configs" / "grpo_sol_7b_full_mix.yaml")
    drift = _config_drift(mix, big, SEVEN_B_FULL_DIFFERENCES)
    assert not drift, f"grpo_sol_7b_full_mix.yaml differs from grpo_sol_mix.yaml outside SEVEN_B_FULL_DIFFERENCES: {sorted(drift)}"
    assert big["policy"]["model"] == "Qwen/Qwen2.5-VL-7B-Instruct" and build_lora(big["policy"]) is None
    assert big["reward"]["device"] == "cuda:1" and len(big["policy"]["max_memory"]) == 2
    kw = model_init_kwargs(big["policy"], big["grpo"])
    assert kw == {"dtype": "float32", "device_map": "sequential", "max_memory": {0: "15GiB", 1: "24GiB"}}


# Everything the second full-weight 7B config (configs/grpo_sol_7b_full_se.yaml, rows 37 and 38, Nov 24, 2026) may set
# differently from the Sol config (StackExchange, the rewrite-scored reward, KL 0.008, unmasked truncations): the 7B
# over two cards as in SEVEN_B_FULL_DIFFERENCES, run 6's reward without length shaping and its shared targets, three
# times the learning rate, twice the steps.
SEVEN_B_FULL_SE_DIFFERENCES = SEVEN_B_FULL_DIFFERENCES | {
    ("reward", "length_penalty"),
    ("reward", "targets_cache"),
    ("grpo", "learning_rate"),
    ("grpo", "max_steps"),
}


def test_7b_full_se_config_is_the_sol_recipe_on_the_7b_at_three_times_the_rate_for_600_steps():
    """configs/grpo_sol_7b_full_se.yaml: the four changes Hector asked for after runs 14 and 36, in one run. The rate
    (3e-6), capped rollouts unmasked, run 6's data and reward (StackExchange alone, rewrite-scored, KL 0.008, no length
    shaping), 600 steps; the cards are the mixed 7B run's."""
    from mmrqr.train.grpo.run import data_sources, model_init_kwargs, targets_cache_path

    sol = load_config(REPO_ROOT / "configs" / "grpo_sol.yaml")
    mix = load_config(REPO_ROOT / "configs" / "grpo_sol_7b_full_mix.yaml")
    big = load_config(REPO_ROOT / "configs" / "grpo_sol_7b_full_se.yaml")
    drift = _config_drift(sol, big, SEVEN_B_FULL_SE_DIFFERENCES)
    assert not drift, f"grpo_sol_7b_full_se.yaml differs from grpo_sol.yaml outside SEVEN_B_FULL_SE_DIFFERENCES: {sorted(drift)}"
    assert big["grpo"]["learning_rate"] == 3e-6 and big["grpo"]["max_steps"] == 600                    # changes 1 and 4
    assert big["grpo"]["mask_truncated_completions"] is False                                         # change 2
    assert data_sources(big) is None and big["paths"]["train_data"].name == "stackexchange"           # change 3
    assert big["reward"]["score"] == "rewrite" and big["grpo"]["beta"] == 0.008 and big["reward"]["length_penalty"] == 0
    for section, key in (("policy", "model"), ("policy", "max_memory"), ("reward", "device"),
                         ("grpo", "vllm_gpu_memory_utilization"), ("grpo", "save_steps")):
        assert big[section][key] == mix[section][key], key                  # the two cards as runs 14 and 36 used them
    assert model_init_kwargs(big["policy"], big["grpo"]) == model_init_kwargs(mix["policy"], mix["grpo"])
    # one targets file for the 3-step test and both seeds, inside the clone
    assert targets_cache_path(big["reward"], REPO_ROOT / "runs/grpo/x") == REPO_ROOT / "runs/grpo/targets_stackexchange_0.6B.npz"


# The five single-change experiments of Nov 29, 2026 (Queue rows 39 to 48, scripts/grpo/sol_7b.sh --exp A to E): each
# config is rows 37 and 38's (configs/grpo_sol_7b_full_se.yaml) with its own change, half the steps, its own name and
# the reward targets read from the shared copy.
SEVEN_B_EXPERIMENT_COMMON = {("run_name",), ("grpo", "max_steps"), ("reward", "targets_cache")}
SEVEN_B_EXPERIMENTS = {
    "A": ("cap1024", {("grpo", "max_completion_length"): 1024, ("grpo", "per_device_train_batch_size"): 1,
                      ("grpo", "gradient_accumulation_steps"): 32, ("grpo", "steps_per_generation"): 32}),
    "B": ("len300", {("reward", "length_penalty"): 0.05, ("reward", "length_free_tokens"): 300}),
    "C": ("append", {("reward", "score"): "append"}),
    "D": ("b04", {("grpo", "beta"): 0.04}),
    "E": ("append_b04", {("reward", "score"): "append", ("grpo", "beta"): 0.04}),
}


def test_7b_experiment_configs_are_rows_37_and_38_with_one_change_each():
    """configs/grpo_sol_7b_full_se_<tag>.yaml: nothing differs from rows 37 and 38's config but the experiment's own
    keys, 300 steps, the name and the shared targets file; every experiment still trains on 2 questions x 16 rollouts
    per optimizer step, and each has its two Queue rows."""
    from mmrqr.train.grpo.run import targets_cache_path

    base = load_config(REPO_ROOT / "configs" / "grpo_sol_7b_full_se.yaml")
    queue = (REPO_ROOT / "docs" / "grpo_runs.md").read_text()
    for letter, (tag, changes) in SEVEN_B_EXPERIMENTS.items():
        cfg = load_config(REPO_ROOT / "configs" / f"grpo_sol_7b_full_se_{tag}.yaml")
        drift = _config_drift(base, cfg, SEVEN_B_EXPERIMENT_COMMON | set(changes))
        assert not drift, f"experiment {letter} differs from grpo_sol_7b_full_se.yaml outside its own keys: {sorted(drift)}"
        assert cfg["run_name"] == f"7b_full_se_{tag}" and cfg["grpo"]["max_steps"] == 300
        for (section, key), value in changes.items():
            assert cfg[section][key] == value != base[section][key], (letter, key)
        g = cfg["grpo"]
        assert g["num_generations"] == 16 and g["per_device_train_batch_size"] * g["gradient_accumulation_steps"] == 32
        assert g["per_device_train_batch_size"] * g["steps_per_generation"] == 32          # one generation per step
        assert g["max_steps"] % g["save_steps"] == 0 and cfg["reward"]["length_free_tokens"] < g["max_completion_length"]
        assert targets_cache_path(cfg["reward"], REPO_ROOT / "runs/grpo/x") == \
            REPO_ROOT / "artifacts/reward_targets/stackexchange_Qwen3-Embedding-0.6B.npz"
        for run in (cfg["run_name"], cfg["run_name"] + "_seed1"):
            assert f"| `{run}` | " in queue, f"no Queue row for {run}"


def test_7b_launcher_runs_an_experiment_by_its_letter(tmp_path):
    """scripts/grpo/sol_7b.sh --exp <letter>: one command for both seeds of an experiment, a 3-step test first, jobs of
    100 steps (A: 50) on two A100s on the class account, no Sol evaluation. The two Queue rows are claimed with --name
    before anything is submitted; a run whose rows have no owner is refused without it, and so is a claim from a clone
    whose git has no name or email (Nov 29, 2026: the commit failed on Sol and left the rows edited)."""
    import os
    import subprocess

    def run(*args, queue=None, email="someone@example.com"):
        env = dict(os.environ, **({"MMRQR_QUEUE": str(queue)} if queue else {}))
        env.update(GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="user.name", GIT_CONFIG_VALUE_0="Someone",
                   GIT_CONFIG_KEY_1="user.email", GIT_CONFIG_VALUE_1=email)
        return subprocess.run(["bash", str(REPO_ROOT / "scripts" / "grpo" / "sol_7b.sh"), "--dry-run", *args],
                              capture_output=True, text=True, cwd=REPO_ROOT, env=env)

    def jobs(out):
        assert out.returncode == 0, out.stderr
        return [l for l in out.stdout.splitlines() if "sbatch --parsable" in l]

    acct = "--account=class_cse57669240fall2026"
    for letter, (tag, _) in SEVEN_B_EXPERIMENTS.items():
        cfg, run_name = f"configs/grpo_sol_7b_full_se_{tag}.yaml", f"7b_full_se_{tag}"
        per_job, limit = (50, "5:00:00") if letter == "A" else (100, "4:00:00")     # A's steps are slower and unmeasured
        smoke, seed0, seed1 = jobs(run("--exp", letter))
        assert smoke.endswith(f"--config {cfg} --run-name {run_name}_smoke --set grpo.max_steps=3 grpo.eval_strategy=no")
        assert seed0.endswith(f"scripts/grpo/sol_train.sbatch --config {cfg}") and "--dependency=afterok:" in seed0
        assert seed1.endswith(f"--config {cfg} --run-name {run_name}_seed1 --set grpo.seed=1")
        for job in (seed0, seed1):
            assert job.startswith(f"MMRQR_NO_EVAL=1 MMRQR_STEPS_PER_JOB={per_job} sbatch") and acct in job
            assert "-G a100:2" in job and "--mem=96G" in job and f"--time={limit}" in job
    assert jobs(run("--exp", "b")) == jobs(run("--exp", "B"))
    (one,) = jobs(run("--exp", "C", "--seed", "1", "--no-smoke", "--steps-per-job", "50"))
    assert one.startswith("MMRQR_NO_EVAL=1 MMRQR_STEPS_PER_JOB=50 sbatch") and one.endswith("--set grpo.seed=1")
    assert run("--exp", "F").returncode == 2
    # the claim: open rows need --name; claimed rows need nothing
    row = "| 45 | `7b_full_se_b04` | {} | the hypothesis | the command | {} |\n"
    open_rows, claimed = tmp_path / "open.md", tmp_path / "claimed.md"
    open_rows.write_text(row.format("open (experiment D)", "open"))
    claimed.write_text(row.format("Someone (Sol, branch `7b-someone`)", "claimed"))
    assert "have no owner yet" in run("--exp", "D", queue=open_rows).stdout
    named = run("--exp", "D", "--name", "Someone", queue=open_rows).stdout
    assert "would claim the Queue rows of 7b_full_se_b04 for Someone" in named and "have no owner yet" not in named
    assert "ok   git name and email set" in named
    # the claim is a commit: without a git email it is refused before the rows are touched (a new Sol account)
    assert "FAIL git has no name or email here" in run("--exp", "D", "--name", "Someone", queue=open_rows, email="").stdout
    assert "git has no name" not in run("--exp", "D", queue=claimed, email="").stdout       # claimed rows: no commit
    again = run("--exp", "D", queue=claimed).stdout
    assert "Queue rows of 7b_full_se_b04 are claimed" in again and "would claim" not in again
    assert open_rows.read_text() == row.format("open (experiment D)", "open")              # a dry run changes nothing


def test_model_init_kwargs_adds_the_card_split_only_when_the_policy_has_one():
    """policy.max_memory turns into device_map sequential plus a budget per card; without it TRL's arguments pass
    through untouched (every 3B config). A --set value is a string: sizes separated by commas. Anything that is not
    a size per card is refused before a model loads (Nov 20, 2026, job 2077452: a bracketed --set value reached
    accelerate one character at a time)."""
    from mmrqr.train.grpo.run import model_init_kwargs

    grpo = {"model_init_kwargs": {"dtype": "float32"}}
    assert model_init_kwargs({"model": "m"}, grpo) == {"dtype": "float32"}
    assert model_init_kwargs({"max_memory": None}, {}) == {}
    want = {"dtype": "float32", "device_map": "sequential", "max_memory": {0: "14GiB", 1: "24GiB"}}
    assert model_init_kwargs({"max_memory": ["14GiB", "24GiB"]}, grpo) == want
    assert model_init_kwargs({"max_memory": "14GiB, 24GiB"}, grpo) == want
    assert grpo == {"model_init_kwargs": {"dtype": "float32"}}          # the config is not modified
    for bad in ("[22GiB, 24GiB]", ["22GiB"], ["22", "24GiB"], "22GiB"):
        with pytest.raises(ValueError, match="policy.max_memory"):
            model_init_kwargs({"max_memory": bad}, grpo)


def test_7b_launcher_submits_a_smoke_then_the_run_on_the_class_account_without_the_sol_eval():
    """scripts/grpo/sol_7b.sh --dry-run prints what a teammate's one command submits: a 3-step test, then the training
    job behind it (afterok, cancelled if the test fails), both on the class account, neither with the Sol evaluation.
    The default is every weight on two A100s; --lora is the adapter-only run on one."""
    import subprocess

    def dry(*args):
        out = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "grpo" / "sol_7b.sh"), "--dry-run", *args],
                             capture_output=True, text=True, cwd=REPO_ROOT)
        assert out.returncode == 0, out.stderr
        return [l for l in out.stdout.splitlines() if "sbatch --parsable" in l]

    acct = "--account=class_cse57669240fall2026"
    for flags, cfg, cards, run in (((), "configs/grpo_sol_7b_full_mix.yaml", "-G a100:2", "7b_full_mix_titlesec_b04"),
                                   (("--lora",), "configs/grpo_sol_7b_mix.yaml", "-G a100:1", "7b_lora_mix_titlesec_b04")):
        smoke, train = dry(*flags)
        cfg = f"--config {cfg}"
        assert acct in smoke and cfg in smoke and "--job-name=mmrqr-smoke" in smoke and smoke.startswith("MMRQR_NO_EVAL=1 ")
        # the full-weight test is the run cut to 3 steps (--smoke's batch of 4 is not what the two cards were sized for)
        assert smoke.endswith("--smoke" if flags else f"--run-name {run}_smoke --set grpo.max_steps=3 grpo.eval_strategy=no")
        assert train.startswith("MMRQR_NO_EVAL=1 sbatch") and acct in train and cfg in train and "--time=8:00:00" in train
        assert cards in smoke and cards in train        # two cards x 8 h is the class QOS's 960 GPU-minutes
        assert "--dependency=afterok:" in train and "--kill-on-invalid-dep=yes" in train and "--smoke" not in train
        (seed1,) = dry(*flags, "--seed", "1", "--no-smoke")
        assert seed1.endswith(f"--run-name {run}_seed1 --set grpo.seed=1") and "afterok" not in seed1
    assert "--mem=96G" in dry("--no-smoke")[0] and "--mem" not in dry("--lora", "--no-smoke")[0]
    # --steps-per-job: jobs of N steps that end at a checkpoint, 4 h each, so two runs fit the 960 GPU-minutes
    (cut,) = dry("--steps-per-job", "100", "--no-smoke", "--seed", "1")
    assert cut.startswith("MMRQR_NO_EVAL=1 MMRQR_STEPS_PER_JOB=100 sbatch") and "--time=4:00:00" in cut and "-G a100:2" in cut
    assert "MMRQR_STEPS_PER_JOB" not in dry("--no-smoke")[0]
    # --config: another full-weight recipe on the same two cards, named by its run_name (rows 37 and 38)
    se = "configs/grpo_sol_7b_full_se.yaml"
    smoke, train = dry("--config", se, "--steps-per-job", "100")
    assert smoke.endswith(f"--config {se} --run-name 7b_full_lr3e-6_s600_smoke --set grpo.max_steps=3 grpo.eval_strategy=no")
    assert train.endswith(f"scripts/grpo/sol_train.sbatch --config {se}") and "-G a100:2" in train and "--mem=96G" in train
    assert train.startswith("MMRQR_NO_EVAL=1 MMRQR_STEPS_PER_JOB=100 sbatch") and acct in train and "--time=4:00:00" in train
    (seed1,) = dry("--config", se, "--steps-per-job", "100", "--seed", "1", "--no-smoke")
    assert seed1.endswith(f"--config {se} --run-name 7b_full_lr3e-6_s600_seed1 --set grpo.seed=1")
    missing = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "grpo" / "sol_7b.sh"), "--dry-run", "--config", "configs/nope.yaml"],
                             capture_output=True, cwd=REPO_ROOT)
    assert missing.returncode == 2
    for wrong in (["--nope"], ["--steps-per-job", "70"], ["--steps-per-job", "x"]):     # 70 is not a checkpoint step
        bad = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "grpo" / "sol_7b.sh"), "--dry-run", *wrong],
                             capture_output=True, cwd=REPO_ROOT)
        assert bad.returncode == 2, wrong


def test_sol_job_keeps_every_100th_checkpoint_but_the_newest(tmp_path):
    """sol_train.sbatch moves every 100th checkpoint into keep/ once a later one exists (save_total_limit would delete
    it): 100 and 200 of a 300-step run, 100 to 500 of a 600-step run. The newest checkpoint stays, the next job
    resumes from it. The loop is cut out of the job script and run on a made-up run folder."""
    import re
    import subprocess

    text = (REPO_ROOT / "scripts" / "grpo" / "sol_train.sbatch").read_text()
    fn = re.search(r"^last_checkpoint\(\) \{.*?^\}", text, re.S | re.M).group(0)
    loop = re.search(r'^    for d in "runs/grpo/\$run/checkpoints/checkpoint-"\*00; do.*?^    done', text, re.S | re.M).group(0)
    ck = tmp_path / "runs" / "grpo" / "r" / "checkpoints"
    for step in (300, 350, 400, 450, 500):
        (ck / f"checkpoint-{step}").mkdir(parents=True)
        (ck / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    script = f"set -euo pipefail\nrun=r\nsleep() {{ :; }}\n{fn}\n{loop}\n"
    out = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert sorted(p.name for p in (tmp_path / "runs/grpo/r/keep").iterdir()) == ["checkpoint-300", "checkpoint-400"]
    assert sorted(p.name for p in ck.iterdir()) == ["checkpoint-350", "checkpoint-450", "checkpoint-500"]
    empty = subprocess.run(["bash", "-c", script.replace("run=r", "run=none")], cwd=tmp_path, capture_output=True, text=True)
    assert empty.returncode == 0, empty.stderr           # no checkpoint yet: nothing to move, no error


def test_stop_after_ends_a_job_at_the_first_checkpoint_past_its_share_and_never_cuts_the_last_step():
    """`--stop-after N` (MMRQR_STEPS_PER_JOB in sol_train.sbatch): the job stops at the first checkpoint at least N
    steps after the step it started from, fresh or resumed, with that checkpoint saved; the run's last step is left to
    finish and merge as usual."""
    from types import SimpleNamespace as NS

    from mmrqr.train.grpo.run import STOPPED_EARLY, stop_at_checkpoint

    def stops_at(start, steps, max_steps=300, save_steps=50):
        cb = stop_at_checkpoint(object, steps)
        for step in range(start + 1, max_steps + 1):
            control = NS(should_save=False, should_training_stop=False)
            cb.on_step_end(NS(save_steps=save_steps), NS(global_step=step, max_steps=max_steps), control)
            if control.should_training_stop:
                assert control.should_save
                return step
        return None

    assert stops_at(0, 100) == 100 and stops_at(100, 100) == 200      # a fresh job, then one resumed from step 100
    assert stops_at(200, 100) is None                                  # the last job runs to step 300 and merges
    assert stops_at(50, 100) == 150 and stops_at(100, 60) == 200      # only ever at a checkpoint step
    assert stops_at(0, 1000) is None
    sbatch = (REPO_ROOT / "scripts" / "grpo" / "sol_train.sbatch").read_text()
    assert '--stop-after "$MMRQR_STEPS_PER_JOB"' in sbatch and f"status == {STOPPED_EARLY}" in sbatch
    train_py = (REPO_ROOT / "scripts" / "grpo" / "02_train.py").read_text()
    assert "raise SystemExit(STOPPED_EARLY)" in train_py


def _run_sol_train(tmp_path, trainer: str, env: dict, checkpoints=(), args=("--config", "configs/x.yaml")):
    """Run scripts/grpo/sol_train.sbatch in a scratch repo with uv, sbatch, squeue and nvidia-smi replaced by stubs:
    `trainer` is the shell body that stands in for 02_train.py (its arguments are in "$@", the run directory is
    $RUN_DIR). Returns (exit status, the trainer's arguments, the sbatch calls, stdout)."""
    import os
    import subprocess

    import shlex
    import shutil

    sleep_command = shutil.which("sleep")
    assert sleep_command is not None
    repo = tmp_path / "repo"
    (repo / "scripts" / "grpo").mkdir(parents=True)
    (repo / "scripts" / "grpo" / "sol_train.sbatch").write_text((REPO_ROOT / "scripts" / "grpo" / "sol_train.sbatch").read_text())
    (repo / "scripts" / "grpo" / "sol_env.sh").write_text("")
    run_dir = repo / "runs" / "grpo" / "r1"
    for c in checkpoints:
        (run_dir / "checkpoints" / f"checkpoint-{c}").mkdir(parents=True)
        (run_dir / "checkpoints" / f"checkpoint-{c}" / "trainer_state.json").write_text("{}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "uv": f'''if [[ "$3" == -c ]]; then echo r1; exit 0; fi
shift 3; echo "$@" > "{tmp_path}/trainer_args"; export RUN_DIR="{run_dir}"
{trainer}''',
        "sbatch": f'echo "$@" >> "{tmp_path}/sbatch_calls"; echo "Submitted batch job 2"',
        # squeue: the job's own tag (-o %k), the user's jobs as "id state tag" lines from $TWINS (--me), else nothing
        "squeue": 'case "$*" in *"-o %k"*) echo "${TAG:-}" ;; *--me*) printf "%s" "${TWINS:-}" ;; esac',
        "scancel": f'echo "$@" >> "{tmp_path}/scancel_calls"', "nvidia-smi": "exit 0",
        # Fake checkpoints are already complete: skip only the monitor's two-minute
        # save-settling delay. Keep sleep 2 for USR1 tests and the short polling sleeps.
        # Otherwise a background monitor can retain captured stdout after the shell
        # exits, racing subprocess.run's 120-second timeout.
        "sleep": f'if [[ "$#" == 1 && "$1" == 120 ]]; then exit 0; fi; exec {shlex.quote(sleep_command)} "$@"',
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text("#!/usr/bin/env bash\n" + body + "\n")
        (bin_dir / name).chmod(0o755)
    out = subprocess.run(["bash", "scripts/grpo/sol_train.sbatch", *args], cwd=repo, capture_output=True, text=True, timeout=120,
                         env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(repo), "SLURM_JOB_ID": "1",
                              "SLURM_JOB_ACCOUNT": "acct", "SLURM_GPUS_ON_NODE": "2", "SLURM_MEM_PER_NODE": "98304", **env})
    read = lambda f: (tmp_path / f).read_text() if (tmp_path / f).exists() else ""
    return out.returncode, read("trainer_args"), read("sbatch_calls"), out.stdout + out.stderr


def test_sol_train_cuts_a_run_into_jobs_at_checkpoints(tmp_path):
    """MMRQR_STEPS_PER_JOB: a job passes --stop-after to the trainer and, when the trainer stops at a new checkpoint
    (status 75), submits the next job with the same cards, memory and arguments and ends cleanly. The first job of a
    run has no checkpoint to list (Nov 21, 2026, jobs 2164141 and 2164142 died there in seconds: `ls` on a missing
    directory under `set -o pipefail`). A stop without a new checkpoint is an error, not another job."""
    chunk = {"MMRQR_STEPS_PER_JOB": "100", "MMRQR_NO_EVAL": "1"}
    save = 'mkdir -p "$RUN_DIR/checkpoints/checkpoint-{0}" && echo "{{}}" > "$RUN_DIR/checkpoints/checkpoint-{0}/trainer_state.json"'
    status, trainer, sbatch, log = _run_sol_train(tmp_path / "a", save.format(100) + "; exit 75", chunk)
    assert status == 0, log
    assert "--stop-after 100" in trainer and "--resume" not in trainer
    assert "--dependency=afterany:1" in sbatch and "-G a100:2" in sbatch and "--mem=98304M" in sbatch and "--account=acct" in sbatch
    assert sbatch.strip().endswith("scripts/grpo/sol_train.sbatch --config configs/x.yaml") and "MMRQR_RESTARTS=0" in sbatch
    assert "steps 0 to 100 done" in log

    status, trainer, sbatch, log = _run_sol_train(tmp_path / "b", save.format(200) + "; exit 75", chunk, checkpoints=(50, 100))
    assert status == 0 and "--resume" in trainer and "steps 100 to 200 done" in log and "afterany" in sbatch, log

    status, _, sbatch, log = _run_sol_train(tmp_path / "c", "exit 75", chunk, checkpoints=(100,))
    assert status == 1 and not sbatch and "without a new checkpoint" in log

    # a job that reaches its checkpoint after the time-limit signal already submitted the next job submits no second one
    status, _, sbatch, log = _run_sol_train(tmp_path / "f", "kill -USR1 $PPID; sleep 2; " + save.format(200) + "; exit 75", chunk, checkpoints=(100,))
    assert status == 0 and len(sbatch.strip().splitlines()) == 1 and "MMRQR_RESTARTS=1" in sbatch, log
    assert "the job submitted at the time-limit signal resumes from checkpoint-200" in log

    # the last job: the trainer finishes the run, nothing more is submitted (MMRQR_NO_EVAL: no Sol evaluation either)
    status, trainer, sbatch, log = _run_sol_train(tmp_path / "d", 'mkdir -p "$RUN_DIR/merged"; exit 0', chunk, checkpoints=(150, 200))
    assert status == 0 and "--resume" in trainer and "--stop-after 100" in trainer and not sbatch, log

    # without the variable nothing changes: no --stop-after, a first job with no checkpoint runs to the end
    status, trainer, sbatch, log = _run_sol_train(tmp_path / "e", 'mkdir -p "$RUN_DIR/merged"; exit 0', {"MMRQR_NO_EVAL": "1"})
    assert status == 0 and "--stop-after" not in trainer and not sbatch, log


def test_sol_train_lets_one_job_of_a_run_train(tmp_path):
    """A run queued twice (Nov 22, 2026: the same job on two class accounts, whichever starts first): the job that
    starts cancels the run's other jobs and trains; a job that finds an older job of its run running leaves without
    training or submitting anything. Jobs of other runs are left alone, and a job without a tag checks nothing."""
    done = 'mkdir -p "$RUN_DIR/merged"; exit 0'
    env = {"MMRQR_NO_EVAL": "1", "SLURM_JOB_ID": "5", "TAG": "mmrqr:r1"}
    cancelled = lambda d: (tmp_path / d / "scancel_calls").read_text().split() if (tmp_path / d / "scancel_calls").exists() else []

    twins = "5 R mmrqr:r1\n7 PD mmrqr:r1\n8 PD mmrqr:other\n9 R mmrqr:r1\n"
    status, trainer, _, log = _run_sol_train(tmp_path / "a", done, {**env, "TWINS": twins}, checkpoints=(200,))
    assert status == 0 and "--resume" in trainer and cancelled("a") == ["7", "9"], log

    status, trainer, sbatch, log = _run_sol_train(tmp_path / "b", done, {**env, "TWINS": "3 R mmrqr:r1\n7 PD mmrqr:r1\n"}, checkpoints=(200,))
    assert status == 0 and not trainer and not sbatch and not cancelled("b") and "job 3 is already running" in log, log

    status, trainer, _, log = _run_sol_train(tmp_path / "c", done, {**env, "TAG": "", "TWINS": "3 R mmrqr:r1\n"}, checkpoints=(200,))
    assert status == 0 and trainer and not cancelled("c"), log


def test_sol_train_fixture_skips_only_the_checkpoint_settling_delay(tmp_path):
    """Already-written fixture checkpoints need no two-minute save wait."""
    import subprocess

    status, _, _, _ = _run_sol_train(tmp_path, "exit 0", {"MMRQR_NO_EVAL": "1"})
    assert status == 0
    stub = tmp_path / "bin" / "sleep"
    # Would time out if the fixture accidentally called the real two-minute sleep.
    subprocess.run([str(stub), "120"], check=True, timeout=2)
    # Non-settling arguments must reach the actual command; don't swallow errors
    # or turn the signal test's two-second synchronization into a no-op.
    invalid = subprocess.run([str(stub), "not-a-duration"], capture_output=True)
    assert invalid.returncode != 0
