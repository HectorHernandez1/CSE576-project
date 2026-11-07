#!/usr/bin/env python
"""Compare two groups of scored rewriters on MRMR, query by query: is a difference larger than the seed noise?

Each group is a list of runs under results/grpo/<run>/ (usually one recipe at several seeds). For every subset it
reports each run's nDCG@10 and Recall@100, the paired difference of every (treatment, baseline) pair with a
bootstrap 95% CI over queries, the same for the seed pairs inside each group (the noise floor), and wins / losses /
ties. For knowledge it breaks the difference down by MRMR category. When the runs' rewrites are present
(`rewrites/merged/<subset>.jsonl`, kept out of git; copy them from Sol), it also describes what was written: median
length, share cut at the token cap, share of one-sentence rewrites, share that kept the prompt's numbered steps, and
the nDCG difference by the treatment's rewrite length.

    uv run python scripts/eval/compare_runs.py --base 3b_full 3b_full_seed1 --treat 3b_full_evqa 3b_full_evqa_seed1
    uv run python scripts/eval/compare_runs.py --base 3b_full_seed1 --treat 3b_full_evqa --rewrites-root ../sol_results
    uv run python scripts/eval/compare_runs.py --base 3b_full_seed1 --treat 3b_full_evqa --mode append   # eval-append/

Metrics are read from results/grpo/<run>/rewrites/merged/eval-replace/<subset>/<retriever>/metrics.json, the
per-query nDCG@10 that scripts/grpo/03_eval_policy.sh writes. Used for docs/evqa_analysis.md (runs 11, 20, 21).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mmrqr.common.config import REPO_ROOT  # noqa: E402

SUBSETS = ["knowledge", "theorem", "negation", "design", "traffic"]
SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")
STEPS_RE = re.compile(r"\(1\)|\bstep 1\b|^1[.)]", re.IGNORECASE | re.MULTILINE)


def locate_run(results: Path, rw_root: Path, run: str) -> tuple[str, Path, Path]:
    """A run is a name under results/grpo/<run>/rewrites/merged/ or, when it contains a slash, a folder that holds
    eval-<mode>/ and <subset>.jsonl itself, such as results/rewrites/Qwen2.5-VL-3B-Instruct (the untrained model) or
    results/rewrites/Qwen2.5-VL-3B-Instruct.no_answer (a prompt variant). Returns the label, the metrics folder and the
    rewrites folder."""
    if "/" in run:
        d = Path(run)
        d = d if d.is_absolute() else REPO_ROOT / d
        return d.name, d, d
    return run, results / "grpo" / run / "rewrites" / "merged", rw_root / run / "rewrites" / "merged"


def metrics_path(folder: Path, subset: str, retriever: str, mode: str = "replace") -> Path:
    return folder / f"eval-{mode}" / subset / retriever / "metrics.json"


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def per_query(m: dict, metric: str = "ndcg_cut_10") -> dict[str, float]:
    return {q: float(v[metric]) for q, v in m["per_query"].items()}


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n_boot: int, seed: int) -> dict:
    """Mean of b - a over the shared queries with a bootstrap 95% CI, plus wins / losses / ties of b over a."""
    qs = sorted(set(a) & set(b))
    d = np.array([b[q] - a[q] for q in qs])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": len(qs), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}


def is_one_sentence(text: str) -> bool:
    t = text.strip()
    return "\n" not in t and len(SENTENCE_END_RE.findall(t)) <= 1


def rewrite_stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    toks = [r.get("n_tokens", len(r["text"].split())) for r in rows]
    return {
        "n": len(rows),
        "median_tokens": statistics.median(toks),
        "capped": sum(r.get("finish_reason") == "length" for r in rows) / len(rows),
        "one_sentence": sum(is_one_sentence(r["text"]) for r in rows) / len(rows),
        "kept_steps": sum(bool(STEPS_RE.search(r["text"])) for r in rows) / len(rows),
        "tokens": {r["query_id"]: t for r, t in zip(rows, toks)},
    }


def fmt_ci(c: dict) -> str:
    return f"{100 * c['mean']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", nargs="+", required=True, help="baseline runs (e.g. one recipe at several seeds)")
    p.add_argument("--treat", nargs="+", required=True, help="treatment runs")
    p.add_argument("--subsets", nargs="+", default=SUBSETS)
    p.add_argument("--retriever", default="dense-Qwen3-Embedding-8B")
    p.add_argument("--mode", default="replace", choices=["replace", "append"],
                   help="which evaluation to read: eval-replace/ (the rewrite is the query) or eval-append/")
    p.add_argument("--results", default=str(REPO_ROOT / "results"), help="where results/grpo/<run>/ metrics live")
    p.add_argument("--rewrites-root", default=None,
                   help="folder holding <run>/rewrites/merged/<subset>.jsonl (default: <results>/grpo)")
    p.add_argument("--n-boot", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None, help="also write every number to this file")
    args = p.parse_args()
    results = Path(args.results)
    rw_root = Path(args.rewrites_root) if args.rewrites_root else results / "grpo"
    located = {r: locate_run(results, rw_root, r) for r in args.base + args.treat}
    labels = {r: located[r][0] for r in located}
    folders = {located[r][0]: (located[r][1], located[r][2]) for r in located}
    args.base, args.treat = [labels[r] for r in args.base], [labels[r] for r in args.treat]
    runs = args.base + args.treat
    out: dict = {"base": args.base, "treat": args.treat, "retriever": args.retriever, "mode": args.mode, "subsets": {}}

    for subset in args.subsets:
        m = {r: load_metrics(metrics_path(folders[r][0], subset, args.retriever, args.mode)) for r in runs}
        pq = {r: per_query(m[r]) for r in runs}
        s: dict = {"runs": {r: {"ndcg10": m[r]["by_category"]["all"]["ndcg_cut_10"],
                                "recall100": m[r]["by_category"]["all"]["recall_100"]} for r in runs},
                   "pairs": {}, "seed_noise": {}}
        print(f"\n## {subset} ({args.retriever}, nDCG@10 x 100)")
        for r in runs:
            print(f"  {r:24s} {100 * s['runs'][r]['ndcg10']:5.1f}   R@100 {100 * s['runs'][r]['recall100']:5.1f}")
        for t in args.treat:
            for b in args.base:
                c = paired_bootstrap(pq[b], pq[t], args.n_boot, args.seed)
                s["pairs"][f"{t} - {b}"] = c
                print(f"  {t} - {b}: {fmt_ci(c)}  (better {c['wins']}, worse {c['losses']}, tied {c['ties']} of {c['n']})")
        for group in (args.base, args.treat):
            for a, b in combinations(group, 2):
                c = paired_bootstrap(pq[a], pq[b], args.n_boot, args.seed)
                s["seed_noise"][f"{b} - {a}"] = c
                print(f"  seed noise {b} - {a}: {fmt_ci(c)}")

        if subset == "knowledge":
            cats = sorted(k for k in m[runs[0]]["by_category"] if k != "all")
            rows = []
            for cat in cats:
                b = np.mean([m[r]["by_category"][cat]["ndcg_cut_10"] for r in args.base])
                t = np.mean([m[r]["by_category"][cat]["ndcg_cut_10"] for r in args.treat])
                rows.append((cat, m[runs[0]]["by_category"][cat]["n_queries"], b, t))
            s["by_category"] = {c: {"n": n, "base": b, "treat": t} for c, n, b, t in rows}
            print("  by category (mean of each group's runs), largest drop first:")
            for cat, n, b, t in sorted(rows, key=lambda x: x[3] - x[2]):
                print(f"    {cat:40s} n={n:3d}  base {100 * b:5.1f}  treat {100 * t:5.1f}  diff {100 * (t - b):+5.1f}")

        stats = {r: rewrite_stats(folders[r][1] / f"{subset}.jsonl") for r in runs}
        if any(stats.values()):
            print("  rewrites: median tokens, % cut at the cap, % one sentence, % kept the prompt's numbered steps")
            s["rewrites"] = {}
            for r, st in stats.items():
                if st:
                    s["rewrites"][r] = {k: v for k, v in st.items() if k != "tokens"}
                    print(f"    {r:24s} {st['median_tokens']:6.0f}  {100 * st['capped']:4.0f}%  "
                          f"{100 * st['one_sentence']:4.0f}%  {100 * st['kept_steps']:4.0f}%")
            have_b = [b for b in args.base if stats[b]]
            for t in args.treat:
                if not stats[t] or not have_b:
                    continue
                b = have_b[0]
                bins = [(0, 25), (25, 60), (60, 150), (150, 10**9)]
                print(f"  {t} - {b} by {t}'s rewrite length (tokens):")
                s.setdefault("by_length", {})[f"{t} - {b}"] = {}
                for lo, hi in bins:
                    qs = [q for q, n in stats[t]["tokens"].items() if lo <= n < hi and q in pq[b] and q in pq[t]]
                    if qs:
                        d = float(np.mean([pq[t][q] - pq[b][q] for q in qs]))
                        s["by_length"][f"{t} - {b}"][f"{lo}-{hi}"] = {"n": len(qs), "mean": d}
                        print(f"    {lo:>4d}-{hi if hi < 10**9 else '':<4} n={len(qs):3d}  {100 * d:+6.1f}")
        out["subsets"][subset] = s

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"\nwritten {args.json}")


if __name__ == "__main__":
    main()
