#!/usr/bin/env python
"""Offline check of a reward target on the E-VQA dev set, before a pair trains on it (docs/evqa_tuning.md step 5).

The trainer pays cos(E(q + r), E(d)) - cos(E(q), E(d)): q the question with its caption, r the rewrite, d the record's
target under `data.target` (section = the gold Wikipedia section, title = the article title in the gold id,
title_section = both). This script pays that reward, with the training embedder and score mode of the E-VQA config,
under every target for dev rewrites whose MRMR verdict is known, and asks of a candidate target:

  across policies   does the mean dev gain order the untrained 3B and the E-VQA runs the way MRMR knowledge nDCG@10
                    (8B retriever, append mode) orders them? The section target does not: its dev reward rose on
                    every run while MRMR fell (docs/evqa_analysis.md section 5).
  per query         does the gain track what the rewrite does to E-VQA's own retrieval: the gold section's nDCG@10
                    among the dev split's ~50k passages under the 8B retriever, in append and replace mode?
  mechanism         what each target pays two oracle rewrites: the gold short answer alone (`gold_answer`, what the
                    collapsed policies learned to say) and the article title alone (naming the entity).

A policy is `--policy NAME=MODEL[@VARIANT]`: MODEL a HF model name (the untrained 3B) or a merged run
(runs/grpo/<run>/merged), VARIANT the prompt variant it trained and was scored with (runs 26 and 27: no_answer).
Each policy's greedy dev rewrites (the prompted rewriter's decoding, configs/index.yaml rewrite.*) are generated in a
child process (one vLLM engine per process) and kept under results/grpo/<run>/rewrites/merged/evqa_dev.jsonl
(untrained: results/rewrites/<slug>[.<variant>]/evqa_dev.jsonl); the passage embeddings under artifacts/evqa/. So a
rerun with another reward embedder or target costs minutes. MRMR knowledge append nDCG is read from the same
folders' eval-append/knowledge/dense-Qwen3-Embedding-8B/metrics.json. Writes `--out` (results/reward_check/).

    scripts/launch.sh evqa_targets uv run python scripts/eval/evqa_target_check.py \\
        --policy untrained=Qwen/Qwen2.5-VL-3B-Instruct --policy 22=runs/grpo/3b_full_evqa_append/merged \\
        --policy 26=runs/grpo/3b_full_evqa_noans_b04/merged@no_answer ...

Needs data/evqa/{dev.jsonl,images/} and the E-VQA captions in the caption cache (both copied from Sol), the
8B retriever and vLLM (the 5090). Benchmarks never run on Sol.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mmrqr.common.config import REPO_ROOT, load_config, model_slug, rewrite_template  # noqa: E402
from mmrqr.common.evaluation import rank_ndcg, spearman  # noqa: E402
from mmrqr.common.mrmr_data import read_jsonl  # noqa: E402
from mmrqr.rewrite.rewrites import apply_rewrite, load_rewrites  # noqa: E402
from mmrqr.train.grpo.data import TARGETS, load_examples, target_text, wiki_title  # noqa: E402

log = logging.getLogger("evqa_target_check")
METRIC_RETRIEVER = "dense-Qwen3-Embedding-8B"
ORACLES = ("oracle: gold answer", "oracle: title")


# --------------------------------------------------------------------------- pure helpers (tested)


def parse_policy(spec: str) -> tuple[str, str, str | None]:
    """'26=runs/grpo/x/merged@no_answer' -> ('26', 'runs/grpo/x/merged', 'no_answer')."""
    name, sep, rest = spec.partition("=")
    if not sep or not name or not rest:
        raise ValueError(f"--policy wants NAME=MODEL[@VARIANT], got {spec!r}")
    model, _, variant = rest.partition("@")
    return name, model, variant or None


def rewrite_dir(model: str, variant: str | None, results_dir: Path) -> Path:
    """Where a policy's rewrites and MRMR evaluations live: a merged run under results/grpo/<run>/rewrites/merged,
    a model name under results/rewrites/<slug>[.<variant>] (how 03_eval_policy.sh and 01_prompted_vlm.py lay them out)."""
    p = Path(model)
    if len(p.parts) > 1 and p.parts[-1] == "merged" and "grpo" in p.parts:
        return results_dir / "grpo" / p.parts[-2] / "rewrites" / "merged"
    return results_dir / "rewrites" / (model_slug(model) + (f".{variant}" if variant else ""))


def mrmr_knowledge_ndcg(rw_dir: Path, mode: str = "append") -> float:
    """Mean nDCG@10 of the policy's MRMR knowledge rewrites under the 8B in `mode`, nan when not scored yet."""
    f = rw_dir / f"eval-{mode}" / "knowledge" / METRIC_RETRIEVER / "metrics.json"
    if not f.exists():
        return float("nan")
    m = json.loads(f.read_text())
    return float(np.mean([v["ndcg_cut_10"] for v in m["per_query"].values()]))


def gold_rank(query_vecs: np.ndarray, passage_vecs: np.ndarray, gold: np.ndarray, chunk: int = 256) -> np.ndarray:
    """1-based rank of each query's gold passage (ties count for the gold); vectors L2-normalized."""
    from mmrqr.train.evqa import gold_ranks

    return gold_ranks(query_vecs, passage_vecs, gold, chunk=chunk)


def summarize(gains: dict[str, float], ndcg_now: dict[str, float], ndcg_base: dict[str, float]) -> dict:
    """Per-query agreement of a target's gain with the retrieval change, on the queries both cover."""
    qs = [q for q in gains if q in ndcg_now]
    g = [gains[q] for q in qs]
    d = [ndcg_now[q] - ndcg_base[q] for q in qs]
    return {"n": len(qs), "gain": float(np.mean(g)) if qs else float("nan"),
            "ndcg10": float(np.mean([ndcg_now[q] for q in qs])) if qs else float("nan"),
            "ndcg10_gain": float(np.mean(d)) if qs else float("nan"),
            "spearman_per_query": spearman(g, d),
            "sign_agreement": float(np.mean([(a > 0) == (b > 0) for a, b in zip(g, d) if b != 0] or [float("nan")]))}


# --------------------------------------------------------------------------- rewrites (one vLLM engine per process)


def generate_rewrites(model: str, variant: str | None, out: Path, cfg: dict, index_cfg: dict, data_dir: Path) -> None:
    from mmrqr.rewrite.prompted_vlm import RewriteStore, VLLMRewriter

    rw = index_cfg["rewrite"]
    recs = read_jsonl(data_dir / "dev.jsonl")
    if cfg["data"].get("max_dev"):
        recs = recs[: int(cfg["data"]["max_dev"])]
    store = RewriteStore(out)
    todo = [r for r in recs if str(r["id"]) not in store.done]
    if not todo:
        log.info("%s: all %d dev rewrites present", out, len(recs))
        return
    instruction = rewrite_template(index_cfg, variant).format(task=cfg["prompt"]["task"]).strip()
    rewriter = VLLMRewriter(model=model, max_new_tokens=rw["max_new_tokens"], temperature=rw["temperature"],
                            gpu_memory_utilization=rw["gpu_memory_utilization"], max_model_len=rw["max_model_len"],
                            max_pixels=rw.get("max_pixels"), max_images=rw.get("max_images", 8))
    # the dev records' image paths are relative to data/evqa, so the "subset" folder is the data dir itself
    rewriter.rewrite_subset(todo, instruction, data_dir, ".", store, batch_size=32)
    # `id` is the record id; RewriteStore keys by query_id, which rewrite_subset sets from it
    log.info("%s: %d dev rewrites written by %s (%s prompt)", out, len(todo), model, variant or "standard")


# --------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "grpo_sol_evqa.yaml"), help="the E-VQA training config")
    p.add_argument("--index-config", default=None)
    p.add_argument("--policy", action="append", default=[], metavar="NAME=MODEL[@VARIANT]")
    p.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    p.add_argument("--retriever", default="Qwen/Qwen3-Embedding-8B", help="the benchmark retriever for E-VQA's own retrieval")
    p.add_argument("--retriever-batch-size", type=int, default=8)
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "reward_check" / "evqa_targets.json"))
    p.add_argument("--generate-only", action="store_true", help="(internal) write one policy's dev rewrites and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if not args.policy:
        raise SystemExit("name at least one --policy NAME=MODEL[@VARIANT]")

    cfg = load_config(args.config)
    index_cfg = load_config(args.index_config)
    data_dir = Path(cfg["paths"]["train_data"])
    data_dir = data_dir if data_dir.is_absolute() else REPO_ROOT / data_dir
    results_dir = Path(index_cfg["paths"]["results_dir"])
    artifacts_dir = Path(index_cfg["paths"]["artifacts_dir"])
    policies = [parse_policy(s) for s in args.policy]
    stores = {name: rewrite_dir(model, variant, results_dir) / "evqa_dev.jsonl" for name, model, variant in policies}

    if args.generate_only:
        (name, model, variant), = policies
        generate_rewrites(model, variant, stores[name], cfg, index_cfg, data_dir)
        return

    # 1. dev rewrites, one child process per policy that lacks them (vLLM engines do not unload cleanly in-process)
    for name, model, variant in policies:
        cmd = [sys.executable, __file__, "--config", args.config, "--generate-only", "--policy", f"{name}={model}" + (f"@{variant}" if variant else "")]
        if args.index_config:
            cmd += ["--index-config", args.index_config]
        log.info("policy %s: dev rewrites -> %s", name, stores[name])
        subprocess.run(cmd, check=True)

    # 2. the dev examples as the trainer builds them (captions in; the prompt variant does not change the reward's inputs)
    from mmrqr.train.grpo.run import load_captions
    captions = load_captions(index_cfg)
    instruction = rewrite_template(index_cfg, None).format(task=cfg["prompt"]["task"]).strip()
    template = index_cfg["text_assembly"]["image_template"]
    dev = load_examples(data_dir, "dev", captions, instruction, template, cfg["data"].get("max_images"), cfg["data"].get("max_dev"))
    recs = {r["id"]: r for r in read_jsonl(data_dir / "dev.jsonl")}
    ids = [e["example_id"] for e in dev]
    original = {e["example_id"]: e["original_query"] for e in dev}
    rewrites: dict[str, dict[str, str]] = {name: load_rewrites(stores[name]) for name, _, _ in policies}
    rewrites[ORACLES[0]] = {i: (recs[i].get("gold_answer") or "") for i in ids}
    rewrites[ORACLES[1]] = {i: wiki_title(recs[i]["answer"]["id"]) for i in ids}
    names = [n for n, _, _ in policies] + list(ORACLES)

    # 3. the training reward under every target
    from mmrqr.common.embedding import Qwen3Embedder
    from mmrqr.train.grpo.reward import EmbeddingReward
    from mmrqr.train.grpo.run import make_embedder

    r = cfg["reward"]
    emb = make_embedder(r, Qwen3Embedder)
    gains: dict[str, dict[str, dict[str, float]]] = {t: {} for t in args.targets}   # target -> policy -> query -> gain
    for t in args.targets:
        reward = EmbeddingReward(emb, r["instruction"], r["score"], r["empty_completion_reward"])
        ex_t = [dict(e, answer=target_text(recs[e["example_id"]]["answer"], t)) for e in dev]
        t0 = time.time()
        reward.precompute(ex_t)
        log.info("target %s: %d targets embedded (%.0f s), mean base cos %.3f", t, len(ex_t), time.time() - t0,
                 float(np.mean(list(reward.base_cos.values()))))
        for name in names:
            rw = rewrites[name]
            use = [i for i in ids if rw.get(i, "").strip()]
            if not use:
                gains[t][name] = {}
                continue
            vals = reward([rw[i] for i in use], example_id=use, original_query=[original[i] for i in use],
                          answer=[target_text(recs[i]["answer"], t) for i in use])
            gains[t][name] = dict(zip(use, map(float, vals)))
    del emb, reward
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    # 4. E-VQA's own retrieval under the benchmark retriever: the gold section among the dev split's passages
    from mmrqr.train.evqa import load_passages

    slug = model_slug(args.retriever)
    cache = artifacts_dir / "evqa" / f"passages_dev.{slug}.npz"
    ret = Qwen3Embedder(args.retriever, max_length=r["max_length"], batch_size=args.retriever_batch_size)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            pids, pvecs = list(z["ids"]), z["emb"]
        log.info("%s: %d passage vectors loaded", cache, len(pids))
    else:
        pids, texts = load_passages(index_cfg["evqa_data"]["m2kr_repo"], "dev")
        t0 = time.time()
        pvecs = ret.encode_docs(texts).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ids=np.array(pids), emb=pvecs)
        log.info("%s: %d passages embedded with %s in %.0f s", cache, len(pids), args.retriever, time.time() - t0)
    pos = {pid: k for k, pid in enumerate(pids)}
    missing = [i for i in ids if recs[i]["answer"]["id"] not in pos]
    if missing:
        log.warning("%d dev gold sections are not in the passage corpus; they are dropped", len(missing))
    rids = [i for i in ids if i not in set(missing)]
    gold = np.array([pos[recs[i]["answer"]["id"]] for i in rids])
    qinstr = index_cfg["embedding"]["query_instructions"]["knowledge"]

    def ndcg_of(texts: list[str]) -> dict[str, float]:
        vecs = ret.encode_queries(texts, qinstr).astype(np.float32)
        return {i: rank_ndcg(int(k)) for i, k in zip(rids, gold_rank(vecs, pvecs, gold))}

    base_ndcg = ndcg_of([original[i] for i in rids])
    log.info("original queries: E-VQA dev nDCG@10 %.3f under %s", float(np.mean(list(base_ndcg.values()))), args.retriever)
    retrieval: dict[str, dict[str, dict[str, float]]] = {"append": {}, "replace": {}}
    for name in names:
        rw = rewrites[name]
        for mode in retrieval:
            retrieval[mode][name] = ndcg_of([apply_rewrite(original[i], rw.get(i), mode) for i in rids])

    # 5. tables
    mrmr = {name: mrmr_knowledge_ndcg(rewrite_dir(model, variant, results_dir)) for name, model, variant in policies}
    report = {"config": str(args.config), "reward_embedder": r["embedder"], "score": r["score"], "retriever": args.retriever,
              "n_dev": len(ids), "n_retrieval": len(rids), "base_ndcg10": float(np.mean(list(base_ndcg.values()))),
              "mrmr_knowledge_append": mrmr, "targets": {}}
    print(f"\nE-VQA dev ({len(ids)} questions): reward = {r['embedder']} cosine gain, {r['score']} mode; retrieval = {args.retriever},"
          f" gold section among {len(pids)} passages; original query nDCG@10 {100 * report['base_ndcg10']:.1f}")
    for t in args.targets:
        rows = {}
        for name in names:
            s = summarize(gains[t][name], retrieval["append"][name], base_ndcg)
            s["ndcg10_replace"] = float(np.mean([retrieval["replace"][name][q] for q in gains[t][name] if q in rids])) if gains[t][name] else float("nan")
            s["mrmr_knowledge_append"] = mrmr.get(name, float("nan"))
            rows[name] = s
        pol = [n for n, _, _ in policies if not math.isnan(mrmr.get(n, float("nan"))) and rows[n]["n"]]
        across_mrmr = spearman([rows[n]["gain"] for n in pol], [mrmr[n] for n in pol])
        pol2 = [n for n, _, _ in policies if rows[n]["n"]]
        across_evqa = spearman([rows[n]["gain"] for n in pol2], [rows[n]["ndcg10"] for n in pol2])
        report["targets"][t] = {"rewriters": rows, "spearman_across_policies_mrmr_knowledge_append": across_mrmr,
                                "spearman_across_policies_evqa_append": across_evqa}
        print(f"\n== target {t}")
        print(f"{'policy':22} {'n':>4} {'gain':>8} {'E-VQA app':>9} {'Δ':>6} {'E-VQA rep':>9} {'rho/query':>9} {'sign':>5} {'MRMR know app':>13}")
        for n in names:
            s = rows[n]
            m = "" if math.isnan(s["mrmr_knowledge_append"]) else f"{100 * s['mrmr_knowledge_append']:13.1f}"
            print(f"{n:22} {s['n']:4d} {s['gain']:+8.4f} {100 * s['ndcg10']:9.1f} {100 * s['ndcg10_gain']:+6.1f} "
                  f"{100 * s['ndcg10_replace']:9.1f} {s['spearman_per_query']:9.3f} {s['sign_agreement']:5.2f} {m}")
        print(f"across policies: Spearman(mean gain, MRMR knowledge append) = {across_mrmr:+.3f} over {len(pol)} policies;"
              f" Spearman(mean gain, E-VQA append nDCG) = {across_evqa:+.3f}   (+1 = the reward orders them as the benchmark does)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
