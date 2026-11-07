"""compare_runs.py: paired bootstrap, answer-form detection, and the end-to-end report on fake results."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("compare_runs", REPO / "scripts" / "eval" / "compare_runs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_bootstrap_counts_and_brackets_the_mean():
    cr = _load()
    a = {f"q{i}": 0.5 for i in range(100)}
    b = {f"q{i}": 0.5 + (0.1 if i < 60 else -0.1 if i < 80 else 0.0) for i in range(100)}
    c = cr.paired_bootstrap(a, b, n_boot=2000, seed=0)
    assert (c["wins"], c["losses"], c["ties"], c["n"]) == (60, 20, 20, 100)
    assert abs(c["mean"] - 0.04) < 1e-9 and c["lo"] < 0.04 < c["hi"]
    assert c == cr.paired_bootstrap(a, b, n_boot=2000, seed=0)  # seeded: the same CI every time


def test_one_sentence_and_numbered_steps():
    cr = _load()
    assert cr.is_one_sentence("This snake eats small mammals, birds, and reptiles.")
    assert cr.is_one_sentence("The New Museum was built in 2007")
    assert not cr.is_one_sentence("It is a snake. It eats mice.")
    assert not cr.is_one_sentence("(1) The problem.\n(2) Think.")
    assert cr.STEPS_RE.search("(1) Identify the essential problem")
    assert cr.STEPS_RE.search("Step 1 - Identifying the problem")
    assert not cr.STEPS_RE.search("This painting is based on the eighth story.")


def _write_run(root: Path, run: str, scores: dict[str, float], texts: dict[str, str]) -> None:
    _write_folder(root / "grpo" / run / "rewrites" / "merged", scores, texts)


def _write_folder(base: Path, scores: dict[str, float], texts: dict[str, str]) -> None:
    d = base / "eval-replace" / "knowledge" / "dense-Qwen3-Embedding-8B"
    d.mkdir(parents=True)
    mean = sum(scores.values()) / len(scores)
    metrics = {"by_category": {"all": {"ndcg_cut_10": mean, "recall_100": 0.9, "n_queries": len(scores)},
                               "Art": {"ndcg_cut_10": mean, "recall_100": 0.9, "n_queries": len(scores)}},
               "per_query": {q: {"ndcg_cut_10": s, "recall_100": 1.0} for q, s in scores.items()}}
    (d / "metrics.json").write_text(json.dumps(metrics))
    (base / "knowledge.jsonl").write_text("\n".join(
        json.dumps({"query_id": q, "text": t, "n_tokens": len(t.split()), "finish_reason": "stop"})
        for q, t in texts.items()))


def test_main_end_to_end(tmp_path, monkeypatch, capsys):
    cr = _load()
    qs = [f"q{i}" for i in range(10)]
    _write_run(tmp_path, "base", {q: 1.0 for q in qs}, {q: "(1) problem. (2) docs. (3) answer. " * 5 for q in qs})
    _write_run(tmp_path, "treat", {q: 0.5 for q in qs}, {q: "It is a snake." for q in qs})
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["compare_runs.py", "--base", "base", "--treat", "treat", "--subsets", "knowledge",
                                     "--results", str(tmp_path), "--n-boot", "200", "--json", str(out)])
    cr.main()
    s = json.loads(out.read_text())["subsets"]["knowledge"]
    assert abs(s["pairs"]["treat - base"]["mean"] + 0.5) < 1e-9
    assert s["rewrites"]["treat"]["one_sentence"] == 1.0 and s["rewrites"]["base"]["kept_steps"] == 1.0
    assert s["by_category"]["Art"]["treat"] == 0.5
    assert "treat - base" in capsys.readouterr().out


def test_a_run_given_as_a_path_is_read_in_place(tmp_path, monkeypatch, capsys):
    """The untrained model's rewrites live under results/rewrites/<slug>/ (a prompt variant under
    results/rewrites/<slug>.<variant>/), not under results/grpo/<run>/rewrites/merged/: a run with a slash in it is
    that folder, labelled by its last component, so the bar for a prompt variant gets a paired CI too."""
    cr = _load()
    qs = [f"q{i}" for i in range(10)]
    _write_run(tmp_path, "treat", {q: 0.5 for q in qs}, {q: "It is a snake." for q in qs})
    untrained = tmp_path / "rewrites" / "Qwen2.5-VL-3B-Instruct.no_answer"
    _write_folder(untrained, {q: 1.0 for q in qs}, {q: "(1) problem. (2) docs." for q in qs})
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["compare_runs.py", "--base", str(untrained), "--treat", "treat", "--subsets",
                                     "knowledge", "--results", str(tmp_path), "--n-boot", "200", "--json", str(out)])
    cr.main()
    s = json.loads(out.read_text())["subsets"]["knowledge"]
    assert abs(s["pairs"]["treat - Qwen2.5-VL-3B-Instruct.no_answer"]["mean"] + 0.5) < 1e-9
    assert s["rewrites"]["Qwen2.5-VL-3B-Instruct.no_answer"]["kept_steps"] == 1.0
    assert "treat - Qwen2.5-VL-3B-Instruct.no_answer" in capsys.readouterr().out
