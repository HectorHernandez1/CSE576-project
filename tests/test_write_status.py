"""write_status.py: the README headline table is a subset of the full table in docs/results.md."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("write_status", REPO / "scripts" / "eval" / "write_status.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_results(ws):
    cell = {"ndcg": 50.0, "recall": 80.0, "n": 10}
    base = {ws.BASE_CAPTIONER: {tag: {s: cell for s in ws.SUBSETS} for tag in ws.REWRITE_RETRIEVERS + ["dense-Qwen3-Embedding-8B"]}}
    rewrites = {}
    for rw in ws.REWRITERS + ["GRPO 3b_first", "GRPO 3b_len"]:
        tags = ws.REWRITE_RETRIEVERS + (["dense-Qwen3-Embedding-8B"] if rw.startswith("GRPO") else [])
        rewrites[rw] = {mode: {tag: {s: cell for s in ws.SUBSETS} for tag in tags} for mode in ws.REWRITE_MODES}
    return base, rewrites


def test_headline_table_is_a_subset_of_the_full_table():
    ws = _load()
    base, rewrites = _fake_results(ws)
    full = ws.rewrite_table(base, rewrites)
    head = ws.rewrite_table(base, rewrites, rewriters=ws.HEADLINE_REWRITERS, grpo_runs=ws.HEADLINE_GRPO_RUNS, paper=False)
    full_rows = {line for line in full.splitlines() if line.startswith("| ")}
    head_rows = {line for line in head.splitlines() if line.startswith("| ")}
    assert head_rows <= full_rows
    assert "Qwen2-VL-2B (replace)" in full and "Qwen2-VL-2B (replace)" not in head
    assert "GRPO 3b_first" in full and "GRPO 3b_first" not in head
    assert "GRPO 3b_len (replace)" in head
    assert "paper: retriever" in full and "paper: retriever" not in head


def test_patch_markers_fills_each_pair_and_skips_missing(tmp_path):
    ws = _load()
    f = tmp_path / "x.md"
    f.write_text("a\n<!-- results:start -->\nold\n<!-- results:end -->\nb\n")
    ws.patch_markers(f, [(ws.MARK_START, ws.MARK_END, "new\n"), (ws.RW_START, ws.RW_END, "ignored\n")])
    assert f.read_text() == "a\n<!-- results:start -->\nnew\n<!-- results:end -->\nb\n"


def test_readme_and_docs_carry_the_markers_the_script_fills():
    ws = _load()
    readme = (REPO / "README.md").read_text()
    docs = (REPO / "docs" / "results.md").read_text()
    assert ws.MARK_START in readme and ws.RW_HEAD_START in readme and ws.RW_START not in readme
    assert ws.MARK_START in docs and ws.RW_START in docs
