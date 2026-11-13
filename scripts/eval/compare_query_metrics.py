#!/usr/bin/env python
"""Compare original and expanded retrieval using saved per-query metrics (CPU only).

Each root must contain <subset>/<retriever>/metrics.json. No rankings or models
are needed. The oracle selects a whole method per query using relevance labels;
it is an upper bound for selection between these methods, not for rank fusion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean


def compare(base: dict, expanded: dict, metric: str, n_boot: int, seed: int):
    for field in ("subset", "retriever", "k"):
        if base.get(field) != expanded.get(field):
            raise ValueError(f"incompatible {field}: {base.get(field)!r} vs {expanded.get(field)!r}")
    a, b = base["per_query"], expanded["per_query"]
    if not a or set(a) != set(b):
        raise ValueError("nonempty, identical query ID sets are required; refusing a partial comparison")
    rows = []
    for qid in sorted(a):
        original, expansion = float(a[qid][metric]), float(b[qid][metric])
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (original, expansion)):
            raise ValueError(f"invalid metric for {qid}")
        delta = expansion - original
        rows.append({"query_id": qid, "original": original, "expanded": expansion,
                     "delta": delta, "winner": "tie" if abs(delta) <= 1e-12 else
                     ("expanded" if delta > 0 else "original"),
                     "selection_oracle": max(original, expansion)})
    deltas = [r["delta"] for r in rows]
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(n_boot))
    result = {"queries": len(rows), "original": mean(r["original"] for r in rows),
              "expanded": mean(r["expanded"] for r in rows), "delta": mean(deltas),
              "delta_ci95": [samples[int(.025 * (n_boot - 1))], samples[int(.975 * (n_boot - 1))]],
              "expanded_wins": sum(r["winner"] == "expanded" for r in rows),
              "original_wins": sum(r["winner"] == "original" for r in rows),
              "ties": sum(r["winner"] == "tie" for r in rows),
              "selection_oracle": mean(r["selection_oracle"] for r in rows)}
    result["oracle_gain_over_best_fixed"] = result["selection_oracle"] - max(result["original"], result["expanded"])
    return result, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-root", type=Path, required=True)
    p.add_argument("--expanded-root", type=Path, required=True)
    p.add_argument("--retriever", default="dense-Qwen3-Embedding-8B")
    p.add_argument("--subsets", nargs="+", default=["knowledge", "theorem", "negation", "design", "traffic"])
    p.add_argument("--metric", choices=["ndcg_cut_10", "recall_100"], default="ndcg_cut_10")
    p.add_argument("--n-boot", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.n_boot < 100:
        p.error("--n-boot must be at least 100")
    results, all_rows = {}, []
    for subset in args.subsets:
        relative = Path(subset) / args.retriever / "metrics.json"
        base = json.loads((args.original_root / relative).read_text())
        expanded = json.loads((args.expanded_root / relative).read_text())
        if base.get("rewrite_mode") is not None or base.get("rewrites") is not None:
            raise ValueError(f"{subset}: original input must be an original-query baseline")
        result, rows = compare(base, expanded, args.metric, args.n_boot, args.seed)
        results[subset] = result
        all_rows.extend({"subset": subset, **r} for r in rows)
    lines = ["# Original versus expanded retrieval", "",
             f"Metric: {args.metric}; scores and differences are multiplied by 100. CIs are paired query bootstrap intervals.", "",
             "| Subset | Queries | Original | Expanded | Difference [95% CI] | Expanded wins | Original wins | Ties | Selection oracle | Oracle gain over best fixed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for subset, r in results.items():
        lo, hi = r["delta_ci95"]
        lines.append(f"| {subset} | {r['queries']} | {100*r['original']:.1f} | {100*r['expanded']:.1f} | "
                     f"{100*r['delta']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] | {r['expanded_wins']} | "
                     f"{r['original_wins']} | {r['ties']} | {100*r['selection_oracle']:.1f} | "
                     f"{100*r['oracle_gain_over_best_fixed']:.1f} |")
    lines += ["", "The selection oracle uses gold relevance labels to choose the better method separately for each query. "
              "It is not a deployable result or an upper bound on rank fusion. Complementarity motivates a fusion test but does not predict its outcome.", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text("\n".join(lines))
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "comparison.json").write_text(json.dumps({"settings": settings, "subsets": results}, indent=2) + "\n")
    with (args.out / "per_query.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print("\n".join(lines))
    print(f"Saved comparison.md, comparison.json and per_query.csv in {args.out}")


if __name__ == "__main__":
    main()
