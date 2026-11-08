import math

from mmrqr.common.evaluation import (evaluate, load_qrels, mean_by_category, rank_ndcg, read_run, spearman,
                                     write_qrels, write_run)


QRELS = {"q1": {"d1": 1, "d2": 1}, "q2": {"d9": 1}}


def test_perfect_and_missing_queries():
    run = {"q1": {"d1": 1.0, "d2": 0.9, "d3": 0.1}}  # q2 absent from the run
    scored = evaluate(run, QRELS)
    assert math.isclose(scored["q1"]["ndcg_cut_10"], 1.0)
    assert math.isclose(scored["q1"]["recall_100"], 1.0)
    assert scored["q2"]["ndcg_cut_10"] == 0.0 and scored["q2"]["recall_100"] == 0.0


def test_partial_ranking():
    # gold d1 at rank 3, d2 not retrieved: DCG = 1/log2(4); IDCG = 1 + 1/log2(3)
    run = {"q1": {"x": 1.0, "y": 0.9, "d1": 0.8}}
    scored = evaluate(run, {"q1": QRELS["q1"]})
    expected = (1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert math.isclose(scored["q1"]["ndcg_cut_10"], expected, rel_tol=1e-6)
    assert math.isclose(scored["q1"]["recall_100"], 0.5)


def test_mean_by_category():
    per_query = {"q1": {"ndcg_cut_10": 1.0}, "q2": {"ndcg_cut_10": 0.0}, "q3": {"ndcg_cut_10": 0.5}}
    cats = {"q1": "math", "q2": "math", "q3": "physics"}
    out = mean_by_category(per_query, cats)
    assert out["all"]["ndcg_cut_10"] == 0.5 and out["all"]["n_queries"] == 3
    assert out["math"]["ndcg_cut_10"] == 0.5 and out["physics"]["ndcg_cut_10"] == 0.5


def test_run_and_qrels_roundtrip(tmp_path):
    run = {"q1": {"d1": 0.5, "d2": 0.7}}
    write_run(run, tmp_path / "run.trec")
    assert read_run(tmp_path / "run.trec") == run
    write_qrels([("q1", "d1", 1), ("q2", "d9", 1)], tmp_path / "qrels.tsv")
    assert load_qrels(tmp_path / "qrels.tsv") == {"q1": {"d1": 1}, "q2": {"d9": 1}}


def test_spearman_and_single_gold_ndcg():
    """Shared by the two offline reward checks (reward_vs_mrmr.py, evqa_target_check.py)."""
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert abs(spearman([1, 2, 3, 4], [1, 3, 2, 4]) - 0.8) < 1e-9
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3])) and math.isnan(spearman([1, 2], [1, 2]))
    assert rank_ndcg(1) == 1.0 and abs(rank_ndcg(2) - 1 / math.log2(3)) < 1e-12
    assert rank_ndcg(10) > 0 == rank_ndcg(11) == rank_ndcg(0)
    assert rank_ndcg(3, k=2) == 0.0
