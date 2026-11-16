#!/usr/bin/env python
"""GRPO step 4: the report for one run (what to show to prove the loop learns).

    uv run python scripts/grpo/04_report_run.py 3b_first                  # tables + curves from the run's logs
    uv run python scripts/grpo/04_report_run.py 3b_first --examples 4     # + untrained vs trained rewrites of 4 dev
                                                                          #   questions, scored with the reward (GPU)

Writes results/grpo/<run>/report.md, curves.png and (with --examples) examples.jsonl. The report reads the latest
checkpoint's trainer_state.json and the completions TRL logged, so it can be run while training is still going.
A run trained on Sol and rendered on the desktop needs --data-dir data/<set> for --examples, since the resolved config
keeps Sol's absolute paths.train_data. A mixed run (data.sources) needs no --data-dir: its sets' directories are kept as
written in the config, relative to the repo root, and --examples splits the questions between the sets.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from mmrqr.common.config import REPO_ROOT, load_config, rewrite_template
from mmrqr.train.grpo.report import (
    completion_examples,
    load_completions,
    load_history,
    plot_curves,
    render_report,
)
from mmrqr.train.grpo.run import (data_sources, load_captions, precompute_targets, reward_target, reward_targets_tag,
                                  run_dir_for)

log = logging.getLogger("grpo_report")


def generate_worker(model: str, examples_file: Path, out_file: Path, max_pixels: int | None, max_new_tokens: int) -> None:
    """Rewrite the examples with one model in its own process (vLLM does not free the GPU cleanly in-process)."""
    from mmrqr.rewrite.prompted_vlm import VLLMRewriter

    examples = json.loads(examples_file.read_text())
    rewriter = VLLMRewriter(model, max_new_tokens=max_new_tokens, temperature=0.0, gpu_memory_utilization=0.75,
                            max_model_len=8192, max_pixels=max_pixels, max_images=8)
    inputs = [rewriter.make_input({"text": e["text"], "images": e["images"]}, e["instruction"], Path(e["data_dir"]), ".")
              for e in examples]
    outs = rewriter.rewrite(inputs)
    out_file.write_text(json.dumps([{"example_id": e["example_id"], "text": t, "finish_reason": fr, "n_tokens": n}
                                    for e, (t, fr, n) in zip(examples, outs)]))


def paired_examples(cfg: dict, index_cfg: dict, run_dir: Path, out_dir: Path, n: int) -> list[dict]:
    """Untrained base vs merged policy on the first n dev questions with captioned images, both scored with the reward
    (the run's own `data.target`, so a title_section run's examples are scored against title + section)."""
    from mmrqr.common.embedding import Qwen3Embedder
    from mmrqr.common.mrmr_data import read_jsonl
    from mmrqr.train.grpo.data import make_example
    from mmrqr.train.grpo.reward import EmbeddingReward

    merged = run_dir / "merged"
    if not merged.exists():
        raise SystemExit(f"no merged policy at {merged}; the run has not finished")
    captions = load_captions(index_cfg)
    instruction = rewrite_template(index_cfg, cfg["prompt"].get("variant")).format(task=cfg["prompt"]["task"]).strip()
    template = index_cfg["text_assembly"]["image_template"]
    sources = data_sources(cfg)
    if sources:   # a mixed run: the n questions are split between its sets, each scored against its own target
        per = [n // len(sources) + (i < n % len(sources)) for i in range(len(sources))]
        parts = [(s["name"], s["dir"], s["target"], k) for s, k in zip(sources, per)]
    else:
        data_dir = Path(cfg["paths"]["train_data"])
        parts = [(None, data_dir if data_dir.is_absolute() else REPO_ROOT / data_dir, reward_target(cfg), n)]
    examples = []
    for name, data_dir, target, k in parts:
        recs = [r for r in read_jsonl(data_dir / "dev.jsonl")
                if len(r["images"]) <= (cfg["data"].get("max_images") or 99) and all(i["sha1"] in captions for i in r["images"])][:k]
        if len(recs) < k:
            raise SystemExit(f"only {len(recs)} of the requested {k} dev questions under {data_dir} have all their images "
                             "captioned; run scripts/grpo/01_caption_train_images.py first")
        for r in recs:
            ex = make_example(r, data_dir, captions, instruction, template, target)
            examples.append({**ex, "text": r["text"], "images": r["images"], "instruction": instruction, "data_dir": str(data_dir),
                             "prompt": None, **({"source": name} if name else {})})
    out_dir.mkdir(parents=True, exist_ok=True)
    ex_file = out_dir / "examples.input.json"
    ex_file.write_text(json.dumps(examples))
    rewrites = {}
    for tag, model in (("base", cfg["policy"]["model"]), ("policy", str(merged))):
        out_file = out_dir / f"examples.{tag}.json"
        cmd = [sys.executable, __file__, "--_generate", model, str(ex_file), str(out_file),
               "--max-pixels", str(cfg["policy"].get("max_pixels") or 0), "--max-new-tokens", str(cfg["grpo"]["max_completion_length"])]
        log.info("rewriting %d dev questions with %s", len(examples), model)
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        rewrites[tag] = {o["example_id"]: o["text"] for o in json.loads(out_file.read_text())}

    r = cfg["reward"]
    embedder = Qwen3Embedder(r["embedder"], max_length=r["max_length"], batch_size=r["batch_size"])
    reward = EmbeddingReward(embedder, r["instruction"], r["score"], r["empty_completion_reward"])
    if sources:
        precompute_targets(reward, examples, cfg, run_dir)
    else:
        reward.precompute(examples, cache=run_dir / "targets.npz", tag=reward_targets_tag(cfg))
    ids = [e["example_id"] for e in examples]
    cols = {"example_id": ids, "original_query": [e["original_query"] for e in examples], "answer": [e["answer"] for e in examples]}
    base_r = reward([rewrites["base"][i] for i in ids], **cols)
    pol_r = reward([rewrites["policy"][i] for i in ids], **cols)
    out = [{"example_id": i, "question": e["original_query"], "base_cos": reward.base_cos[i],
            "base_rewrite": rewrites["base"][i], "base_reward": b, "policy_rewrite": rewrites["policy"][i], "policy_reward": p}
           for i, e, b, p in zip(ids, examples, base_r, pol_r)]
    with open(out_dir / "examples.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    for tmp in (ex_file, out_dir / "examples.base.json", out_dir / "examples.policy.json"):
        tmp.unlink(missing_ok=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_name", nargs="?")
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "grpo.yaml"), help="only for paths/runs_dir; the run's own resolved config is used")
    p.add_argument("--index-config", default=None)
    p.add_argument("--out-dir", default=None, help="default: results/grpo/<run_name>")
    p.add_argument("--data-dir", default=None,
                   help="training-set directory for --examples when the run trained elsewhere (overrides paths.train_data of the run's resolved config, e.g. data/evqa for a Sol run rendered on the desktop)")
    p.add_argument("--examples", type=int, default=0, help="dev questions to rewrite with the untrained and trained policy (GPU)")
    p.add_argument("--every", type=int, default=10, help="row spacing of the training table")
    p.add_argument("--_generate", nargs=3, metavar=("MODEL", "EXAMPLES", "OUT"), help=argparse.SUPPRESS)
    p.add_argument("--max-pixels", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--max-new-tokens", type=int, default=500, help=argparse.SUPPRESS)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if args._generate:
        model, ex, out = args._generate
        generate_worker(model, Path(ex), Path(out), args.max_pixels or None, args.max_new_tokens)
        return
    if not args.run_name:
        p.error("run_name is required")
    base_cfg = load_config(args.config)
    base_cfg["run_name"] = args.run_name
    run_dir = run_dir_for(base_cfg)
    resolved = run_dir / "config.resolved.json"
    cfg = json.loads(resolved.read_text())["grpo"] if resolved.exists() else base_cfg
    if args.data_dir:
        cfg["paths"]["train_data"] = args.data_dir
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "results" / "grpo" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train, evals = load_history(run_dir)
    if not train:
        raise SystemExit(f"no checkpoint with a log history under {run_dir}/checkpoints")
    log.info("%s: %d training steps, %d dev evals logged", args.run_name, len(train), len(evals))
    plot_curves(train, evals, out_dir / "curves.png")
    logged = completion_examples(load_completions(run_dir))
    paired = paired_examples(cfg, load_config(args.index_config), run_dir, out_dir, args.examples) if args.examples else []
    report = render_report(args.run_name, cfg, train, evals, "curves.png", logged, paired, every=args.every)
    (out_dir / "report.md").write_text(report)
    print(f"report: {out_dir / 'report.md'}\ncurves: {out_dir / 'curves.png'}")


if __name__ == "__main__":
    main()
