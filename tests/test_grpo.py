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
    (tmp_path / "checkpoints" / "checkpoint-50").mkdir(parents=True)
    assert resume_from(tmp_path, resume=True) is True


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


@pytest.mark.parametrize("name", ["grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml"])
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


@pytest.mark.parametrize("name", ["grpo.yaml", "grpo_sol.yaml", "grpo_sol_evqa.yaml"])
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
