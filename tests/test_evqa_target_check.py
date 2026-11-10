"""evqa_target_check.py: the pure parts of the E-VQA reward-target check (policy specs, result folders, summaries)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("evqa_target_check", REPO / "scripts" / "eval" / "evqa_target_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_policy_spec_and_result_folders(tmp_path):
    m = _load()
    assert m.parse_policy("26=runs/grpo/3b_full_evqa_noans_b04/merged@no_answer") == ("26", "runs/grpo/3b_full_evqa_noans_b04/merged", "no_answer")
    assert m.parse_policy("untrained=Qwen/Qwen2.5-VL-3B-Instruct") == ("untrained", "Qwen/Qwen2.5-VL-3B-Instruct", None)
    for bad in ("nomodel", "=x", "a="):
        with pytest.raises(ValueError, match="NAME=MODEL"):
            m.parse_policy(bad)
    res = tmp_path / "results"
    # a merged run's rewrites sit where 03_eval_policy.sh writes them; a model name where 01_prompted_vlm.py does
    assert m.rewrite_dir("runs/grpo/3b_full_evqa_append/merged", None, res) == res / "grpo" / "3b_full_evqa_append" / "rewrites" / "merged"
    assert m.rewrite_dir("/abs/runs/grpo/r/merged", "no_answer", res) == res / "grpo" / "r" / "rewrites" / "merged"
    assert m.rewrite_dir("Qwen/Qwen2.5-VL-3B-Instruct", None, res) == res / "rewrites" / "Qwen2.5-VL-3B-Instruct"
    assert m.rewrite_dir("Qwen/Qwen2.5-VL-3B-Instruct", "no_answer", res) == res / "rewrites" / "Qwen2.5-VL-3B-Instruct.no_answer"


def test_mrmr_knowledge_ndcg_reads_the_append_metrics(tmp_path):
    m = _load()
    d = tmp_path / "eval-append" / "knowledge" / m.METRIC_RETRIEVER
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"per_query": {"a": {"ndcg_cut_10": 0.5}, "b": {"ndcg_cut_10": 1.0}}}))
    assert m.mrmr_knowledge_ndcg(tmp_path) == 0.75
    assert math.isnan(m.mrmr_knowledge_ndcg(tmp_path / "nowhere"))


def test_summary_pairs_gains_with_retrieval_changes():
    m = _load()
    gains = {"q1": 0.1, "q2": -0.1, "q3": 0.05, "q4": 0.2}
    base = {"q1": 0.0, "q2": 0.5, "q3": 0.5, "q4": 0.0}
    now = {"q1": 0.5, "q2": 0.0, "q3": 0.5, "q4": 1.0}          # q3 unchanged, q4 only in retrieval
    s = m.summarize(gains, now, base)
    assert s["n"] == 4 and abs(s["gain"] - 0.0625) < 1e-12 and s["ndcg10"] == 0.5 and abs(s["ndcg10_gain"] - 0.25) < 1e-12
    assert s["sign_agreement"] == 1.0                           # q3's zero change is left out of the sign test
    assert s["spearman_per_query"] > 0.5
    empty = m.summarize({}, now, base)
    assert empty["n"] == 0 and math.isnan(empty["gain"])


def test_gold_rank_matches_the_builder():
    m = _load()
    np = pytest.importorskip("numpy")
    q = np.eye(3, dtype=np.float32)
    passages = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.7, 0.7, 0]], dtype=np.float32)
    passages /= np.linalg.norm(passages, axis=1, keepdims=True)
    assert m.gold_rank(q, passages, np.array([0, 3, 2])).tolist() == [1, 2, 1]
