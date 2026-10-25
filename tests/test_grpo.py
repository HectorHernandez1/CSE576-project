import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmrqr.common.config import REPO_ROOT, load_config
from mmrqr.train.grpo.data import load_examples, make_example, to_dataset
from mmrqr.train.grpo.reward import EmbeddingReward, completion_text, rank_score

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
    assert set(ds.column_names) == {"prompt", "images", "example_id", "original_query", "answer", "site"}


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
        files = property(lambda self: self.z.files)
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


def test_sol_config_only_differs_from_the_desktop_config_where_documented():
    """The Sol config is the desktop recipe plus the documented Sol differences; any other difference is drift."""
    desktop = load_config(REPO_ROOT / "configs" / "grpo.yaml")
    sol = load_config(REPO_ROOT / "configs" / "grpo_sol.yaml")

    def flatten(d, prefix=()):
        for k, v in d.items():
            if isinstance(v, dict) and k != "model_init_kwargs":
                yield from flatten(v, prefix + (k,))
            else:
                yield prefix + (k,), v

    a, b = dict(flatten(desktop)), dict(flatten(sol))
    allowed = lambda k: any(k[: len(d)] == d for d in SOL_DIFFERENCES)   # a documented key or anything under it (lora.*)
    drift = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k) and not allowed(k)}
    drift |= {k for k in a.keys() ^ b.keys() if not allowed(k)}   # a key present in one file only, even if null
    assert not drift, f"grpo_sol.yaml differs from grpo.yaml outside SOL_DIFFERENCES: {sorted(drift)}"


@pytest.mark.parametrize("name", ["grpo.yaml", "grpo_sol.yaml"])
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


# ----------------------------------------------------------------- retrieval reward (docs/retrieval_reward.md)

def test_rank_score_functions():
    assert rank_score(1, "mrr") == 1.0 and rank_score(4, "mrr") == 0.25
    assert rank_score(1, "ndcg10") == 1.0 and rank_score(3, "ndcg10") == pytest.approx(0.5)
    assert rank_score(10, "ndcg10") > 0 and rank_score(11, "ndcg10") == 0.0
    assert rank_score(5, "recall@5") == 1.0 and rank_score(6, "recall@5") == 0.0
    with pytest.raises(ValueError):
        rank_score(1, "mean")


def _pool_examples():
    """Three 3dprinting questions with distinct answers and one cooking question: the cooking answer must never
    be in a 3dprinting pool."""
    return [
        {"example_id": "p1", "site": "3dprinting", "original_query": "raft brim print", "answer": "raft adhesion brim layer"},
        {"example_id": "p2", "site": "3dprinting", "original_query": "thin layer print", "answer": "thin layer layer"},
        {"example_id": "p3", "site": "3dprinting", "original_query": "print adhesion", "answer": "adhesion adhesion print"},
        {"example_id": "c1", "site": "cooking", "original_query": "raft", "answer": "raft raft raft"},
    ]


def test_retrieval_reward_ranks_the_answer_among_the_sites_answers(tmp_path):
    emb = FakeEmbedder()
    reward = EmbeddingReward(emb, "inst", score="retrieval", rank_fn="mrr")
    ex = _pool_examples()
    reward.precompute(ex, cache=tmp_path / "targets.npz")
    ids, matrix = reward.pool("3dprinting")
    assert sorted(ids) == ["p1", "p2", "p3"] and matrix.shape == (3, len(FakeEmbedder.vocab))
    assert reward.pool("cooking")[0] == ["c1"]
    # the base score is f(rank(original query)) within the site pool
    assert reward.base_cos["c1"] == 1.0                    # alone in its pool: rank 1
    assert 0 < reward.base_cos["p1"] <= 1.0

    # a rewrite equal to its own answer ranks first -> reward = 1 - base; a rewrite that is another site answer ranks it below
    r = reward(["raft adhesion brim layer", "thin layer layer", "   "], example_id=["p1"] * 3,
               original_query=["raft brim print"] * 3, answer=["raft adhesion brim layer"] * 3, site=["3dprinting"] * 3)
    assert r[0] == pytest.approx(1.0 - reward.base_cos["p1"])
    assert reward.rank_of("p1", emb._vec("thin layer layer")) >= 2 and r[1] < r[0]
    assert r[2] == -1.0                                      # empty keeps the fixed penalty

    # cache round trip keeps sites and the mode; a cosine reward refuses the retrieval cache
    reward2 = EmbeddingReward(emb, "inst", score="retrieval")
    assert reward2.precompute(ex, cache=tmp_path / "targets.npz") == 0
    assert reward2.site_of["p1"] == "3dprinting" and reward2.base_cos["p1"] == pytest.approx(reward.base_cos["p1"])
    with pytest.raises(ValueError):
        EmbeddingReward(emb, "inst").precompute(ex, cache=tmp_path / "targets.npz")


def test_retrieval_reward_gain_is_zero_for_the_original_query_and_logs_ranks():
    emb = FakeEmbedder()
    reward = EmbeddingReward(emb, "inst", score="retrieval", rank_fn="ndcg10")
    ex = _pool_examples()
    reward.precompute(ex)
    logged = {}
    r = reward([e["original_query"] for e in ex], example_id=[e["example_id"] for e in ex],
               original_query=[e["original_query"] for e in ex], answer=[e["answer"] for e in ex],
               site=[e["site"] for e in ex], log_metric=lambda k, v: logged.__setitem__(k, v))
    assert all(abs(x) < 1e-9 for x in r)                     # rewrite == original query: no gain, no loss
    assert {"reward/base_rank_score", "reward/rewrite_rank_score", "reward/rewrite_rank", "reward/rewrite_top1"} <= set(logged)


def test_retrieval_reward_without_a_site_ranks_against_all_answers_with_a_warning(caplog):
    """An example with no site (an old jsonl, or a hand-made dev example) is ranked in the global pool, which is
    easier than its own site's, so it is logged. A new site becomes its own pool as soon as its first answer is in."""
    emb = FakeEmbedder()
    reward = EmbeddingReward(emb, "inst", score="retrieval")
    reward.precompute(_pool_examples())
    with caplog.at_level("WARNING"):
        r = reward(["adhesion adhesion print"], example_id=["new"], original_query=["print adhesion"],
                   answer=["adhesion adhesion print"], site=[""])
    ids, _ = reward.pool("")
    assert len(ids) == 5 and "no answer pool" in caplog.text   # all four plus the new example
    assert r[0] >= 0
    reward(["raft"], example_id=["q9"], original_query=["raft"], answer=["raft raft"], site=["quilting"])
    assert reward.pool("quilting")[0] == ["q9"]                  # a site of one: rank is always 1, zero signal


def test_examples_carry_the_site(tmp_path):
    from mmrqr.train.grpo.data import make_example
    rec = {"id": "x-1", "site": "x.stackexchange.com", "text": "q", "images": [], "answer": {"text": "a"}}
    assert make_example(rec, tmp_path, {}, "inst")["site"] == "x.stackexchange.com"
@pytest.mark.parametrize("name", ["grpo.yaml", "grpo_sol.yaml"])
def test_smoke_budget_is_compatible_with_the_length_penalty(name):
    """`--smoke` shrinks max_completion_length to 64 while the configs set length_free_tokens 128; the reward refuses
    free >= budget, so run.py scales the free zone down (the retrieval smoke on Sol died on this, Oct 25, 2026)."""
    from mmrqr.train.grpo.run import smoke_overrides

    cfg = load_config(REPO_ROOT / "configs" / name)
    g = smoke_overrides(cfg["grpo"])
    free = cfg["reward"].get("length_free_tokens", 0)
    if free >= g["max_completion_length"]:
        free = g["max_completion_length"] // 4
    EmbeddingReward(FakeEmbedder(), "inst", length_penalty=cfg["reward"].get("length_penalty", 0.0),
                    length_free_tokens=free, max_completion_tokens=g["max_completion_length"])  # must not raise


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
    resolved.write_text(json.dumps(cfg))
    mod.refuse_changed_settings_on_resume(dict(cfg, paths={"x": "/elsewhere"}), resolved)          # paths may differ
    mod.refuse_changed_settings_on_resume({**cfg, "grpo": {"learning_rate": 1e-6, "max_steps": 600}}, resolved)  # allowed
    with pytest.raises(SystemExit):
        mod.refuse_changed_settings_on_resume({**cfg, "grpo": {"learning_rate": 5e-6, "max_steps": 300}}, resolved)
    with pytest.raises(SystemExit):
        mod.refuse_changed_settings_on_resume({**cfg, "reward": {"score": "append"}}, resolved)
