#!/usr/bin/env python
"""Live demo for the M3 video: trained 7B rewriter -> Qwen3-Embedding-4B dense retrieval over MRMR.

For each question it shows the query and its image, rewrites it live with the trained 7B policy (default rewrite
prompt, temperature 0, replace mode), retrieves the top documents with the dense 4B index, and compares the gold
document's rank for the original query, the untrained 7B's rewrite (both read from the saved eval runs) and the live
trained rewrite. The presenter presses Enter between questions.

The questions are hand-picked examples where the trained policy reaches gold rank 1 in the saved eval; they are not
the average result.

    uv run python scripts/demo/live_demo.py                 # the default five questions, one per subset
    uv run python scripts/demo/live_demo.py --set 10        # all ten
    uv run python scripts/demo/live_demo.py --ids theorem:test_Physics_146 traffic:75

Everything the libraries print (vLLM, transformers, CUDA) goes to results/demo/<timestamp>.log; the screen shows only
the demo. Each run is saved to results/demo/<timestamp>.jsonl.
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------------------------- keep the screen clean
# Library output (vLLM's logger writes to stdout, its engine subprocess and CUDA write to the inherited fds) is sent to
# a log file at the fd level, before anything heavy is imported. The demo writes to a duplicate of the terminal's fd.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import argparse
import json
import shutil
import subprocess
import textwrap
import threading
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

from mmrqr.common.config import REPO_ROOT  # light import: yaml and pathlib only

OUT = os.fdopen(os.dup(1), "w", buffering=1)  # the terminal, kept before fds 1 and 2 are redirected

# The demo questions: two per subset, the first of each pair is the default five. Each reaches gold rank 1 with the
# trained policy in the saved eval. Run live (one at a time, so the rewrite can drift from the batched saved one), seven
# reach rank 1; design 65 (rank 2), negation 216497 (3), design 64 (3) and traffic 4 (10) do not, and no other question
# passing the same filters does (scripts/demo/README.md).
QUESTIONS = {
    "knowledge": ["validation_Clinical_Medicine_16", "validation_Chemistry_21"],
    "theorem": ["test_Physics_146", "test_Finance_97"],
    "negation": ["356612", "216497"],
    "design": ["65", "64"],
    "traffic": ["75", "4"],
}
SUBSETS = list(QUESTIONS)
EMBEDDER = "Qwen/Qwen3-Embedding-4B"
EMB_SLUG = "dense-Qwen3-Embedding-4B"
SAVED = {  # saved eval runs (results/.../<subset>/dense-Qwen3-Embedding-4B/run.trec)
    "original": "results/Qwen2-VL-2B-Instruct/{s}/" + EMB_SLUG,
    "untrained": "results/rewrites/Qwen2.5-VL-7B-Instruct/eval-replace/{s}/" + EMB_SLUG,
    "trained_saved": "results/grpo/7b_full_lr3e-6_s600/rewrites/merged/eval-replace/{s}/" + EMB_SLUG,
}
TOP_K = 100
LOG_PATH: Path | None = None  # set once the run's log file is open


# ---------------------------------------------------------------------------------------------- terminal output
class Style:
    on = True

    @classmethod
    def w(cls, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if cls.on else text


def bold(t: str) -> str: return Style.w("1", t)
def dim(t: str) -> str: return Style.w("2", t)
def cyan(t: str) -> str: return Style.w("1;36", t)
def green(t: str) -> str: return Style.w("1;32", t)
def yellow(t: str) -> str: return Style.w("1;33", t)
def red(t: str) -> str: return Style.w("1;31", t)


def say(text: str = "") -> None:
    OUT.write(text + "\n")
    OUT.flush()


def width() -> int:
    try:
        return max(60, min(os.get_terminal_size(OUT.fileno()).columns, 110))
    except OSError:
        return 100


def wrap(text: str, indent: str = "  ") -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        if not para.strip():
            lines.append("")
            continue
        lines += textwrap.wrap(para.strip(), width=width() - len(indent), break_long_words=True) or [""]
    while lines and not lines[-1]:
        lines.pop()
    return [indent + l if l else "" for l in lines]


def wait_enter(prompt: str) -> None:
    OUT.write(prompt)
    OUT.flush()
    if not sys.stdin.readline():  # stdin closed (not a terminal): carry on without waiting
        say()


def rule(title: str = "") -> None:
    w = width()
    say(cyan(("━━ " + title + " ").ljust(w, "━") if title else "━" * w))


# ---------------------------------------------------------------------------------------------- ranks
def gold_rank(scores: dict[str, float], gold: dict[str, int]) -> int | None:
    """1-based rank of the best-ranked relevant document; ties broken as the question picker did (doc id descending)."""
    ranked = sorted(scores.items(), key=lambda x: (x[1], x[0]), reverse=True)
    return next((i + 1 for i, (d, _) in enumerate(ranked) if gold.get(d, 0) > 0), None)


def fmt_rank(r: int | None) -> str:
    return f">{TOP_K}" if r is None else str(r)


def color_rank(r: int | None) -> str:
    s = fmt_rank(r)
    return green(s) if r == 1 else yellow(s) if r is not None and r <= 10 else red(s)


# ---------------------------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=int, choices=[5, 10], default=5,
                   help="5: one question per subset (default); 10: those five, then the second of each pair")
    p.add_argument("--ids", nargs="+", metavar="SUBSET:QID",
                   help="pick questions instead of --set; a bare id works for the ten built-in questions")
    p.add_argument("--model", default="runs/grpo/7b_full_lr3e-6_s600/merged", help="rewriter (merged policy)")
    p.add_argument("--max-new-tokens", type=int, default=2048,
                   help="rewrite length cap (default 2048; the report's results used 1024, training used 500)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.62,
                   help="vLLM's share of the GPU; the rest holds the 4B embedder (default 0.62 on the 5090)")
    p.add_argument("--rewrite-lines", type=int, default=15, help="show at most this many lines of the rewrite")
    p.add_argument("--open-images", action="store_true", help="open each query image in the system viewer")
    p.add_argument("--no-wait", action="store_true", help="do not wait for Enter (for test runs)")
    p.add_argument("--no-color", action="store_true")
    return p.parse_args()


def pick_questions(args: argparse.Namespace) -> list[tuple[str, str]]:
    if not args.ids:
        order = [(s, ids[0]) for s, ids in QUESTIONS.items()]
        if args.set == 10:
            order += [(s, ids[1]) for s, ids in QUESTIONS.items()]
        return order
    out = []
    for item in args.ids:
        if ":" in item:
            s, qid = item.split(":", 1)
            if s not in SUBSETS:
                sys.exit(f"unknown subset {s!r} in {item!r}; subsets: {', '.join(SUBSETS)}")
        else:
            hits = [s for s, ids in QUESTIONS.items() if item in ids]
            if len(hits) != 1:
                sys.exit(f"{item!r} is not one of the built-in questions; write it as SUBSET:QID")
            s, qid = hits[0], item
        out.append((s, qid))
    return out


def main() -> int:
    args = parse_args()
    Style.on = not args.no_color
    questions = pick_questions(args)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = REPO_ROOT / "results" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    global LOG_PATH
    jsonl_path, log_path = out_dir / f"{stamp}.jsonl", out_dir / f"{stamp}.log"
    LOG_PATH = log_path
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)

    say()
    say(bold("Multimodal query rewriting: live demo"))
    say(f"  rewriter   {args.model}  (GRPO-trained 7B, default prompt, temperature 0, replace mode)")
    say(f"  retriever  {EMBEDDER} dense index over MRMR")
    say(dim(f"  note: --max-new-tokens {args.max_new_tokens} (the report's results used 1024; training used 500)"))
    say(dim(f"  saving to {jsonl_path.relative_to(REPO_ROOT)}"))
    say()
    say("Loading models ...")

    t_start = time.time()
    from mmrqr.common.config import ArtifactLayout, load_config, rewrite_template
    from mmrqr.common.embedding import Qwen3Embedder
    from mmrqr.common.evaluation import load_qrels, read_run
    from mmrqr.common.mrmr_data import load_subset
    from mmrqr.common.text_assembly import doc_text, query_text
    from mmrqr.index.captioning import CaptionCache
    from mmrqr.index.retrieval import DenseRetriever
    from mmrqr.rewrite.prompted_vlm import VLLMRewriter

    cfg = load_config()
    data_dir, artifacts_dir = cfg["paths"]["data_dir"], cfg["paths"]["artifacts_dir"]
    rw, emb_cfg = cfg["rewrite"], cfg["embedding"]
    layout = ArtifactLayout(artifacts_dir, cfg["captioning"]["model"], EMBEDDER)
    captions = CaptionCache(layout.captions_file).captions
    template = cfg["text_assembly"]["image_template"]
    prompt = rewrite_template(cfg, None)  # rewrite.prompt_template, no variant

    needed = sorted({s for s, _ in questions})
    data, saved = {}, {}
    for s in needed:
        corpus, queries, qrels_path = load_subset(data_dir, s)
        data[s] = {"docs": {d["id"]: d for d in corpus}, "queries": {q["id"]: q for q in queries},
                   "qrels": load_qrels(qrels_path)}
        saved[s] = {k: read_run(REPO_ROOT / v.format(s=s) / "run.trec") for k, v in SAVED.items()}
    for s, qid in questions:
        if qid not in data[s]["queries"]:
            raise SystemExit(f"no query {qid!r} in {s}")

    t = time.time()
    model = REPO_ROOT / args.model if (REPO_ROOT / args.model).exists() else args.model  # a path or a hub name
    rewriter = VLLMRewriter(model=str(model),
                            max_new_tokens=args.max_new_tokens, temperature=rw["temperature"],
                            gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=rw["max_model_len"],
                            max_pixels=rw.get("max_pixels"), max_images=rw.get("max_images", 8))
    t_rewriter = time.time() - t
    say(f"  rewriter loaded in {t_rewriter:.0f} s")

    t = time.time()
    embedder = Qwen3Embedder(EMBEDDER, max_length=emb_cfg["max_length"], dtype=emb_cfg["dtype"], batch_size=8)
    retrievers = {s: DenseRetriever(layout.dense_index_dir(s)) for s in needed}
    t_retriever = time.time() - t
    say(f"  embedder and {len(retrievers)} index(es) loaded in {t_retriever:.0f} s")

    def instruction(s: str) -> str:
        return prompt.format(task=rw["tasks"][s]).strip()

    # Warm-up on a query outside the demo set, so no demo prompt is already in vLLM's prefix cache.
    t = time.time()
    s0 = questions[0][0]
    demo_ids = {qid for s, qid in questions if s == s0}
    warm_q = next(q for qid, q in data[s0]["queries"].items() if qid not in demo_ids)
    (warm_text, _, _), = rewriter.rewrite([rewriter.make_input(warm_q, instruction(s0), data_dir, s0)])
    vec = embedder.encode_queries([warm_text], emb_cfg["query_instructions"][s0])
    retrievers[s0].search([str(warm_q["id"])], vec, TOP_K)
    t_warm = time.time() - t
    say(f"  warm-up generation done in {t_warm:.0f} s")

    with open(jsonl_path, "a") as f:
        f.write(json.dumps({"type": "run", "started": stamp, "model": args.model, "embedder": EMBEDDER,
                            "prompt": "rewrite.prompt_template", "temperature": rw["temperature"], "mode": "replace",
                            "max_new_tokens": args.max_new_tokens, "gpu_memory_utilization": args.gpu_memory_utilization,
                            "questions": [f"{s}:{q}" for s, q in questions], "load_rewriter_s": round(t_rewriter, 1),
                            "load_embedder_and_indexes_s": round(t_retriever, 1), "warmup_s": round(t_warm, 1),
                            "startup_s": round(time.time() - t_start, 1)}) + "\n")

    say()
    if args.no_wait:
        say(bold(f"Ready: {len(questions)} question(s)."))
    else:
        wait_enter(bold(f"Ready: {len(questions)} question(s). Press Enter to start "))
    results = []
    for i, (s, qid) in enumerate(questions, 1):
        d = data[s]
        q, gold = d["queries"][qid], d["qrels"].get(qid, {})
        image_paths = [str(data_dir / s / img["path"]) for img in sorted(q.get("images", []), key=lambda x: int(x["n"]))]

        say()
        rule(f"Question {i}/{len(questions)}   subset: {s}   query id: {qid}")
        say(bold("Query"))
        if (q.get("text") or "").strip():
            for line in wrap(q["text"])[:8]:
                say(line)
        else:
            say(dim("  (no text: the query is the image alone)"))
        for p in image_paths:
            say(f"  {bold('Image')} {p}")
        if args.open_images and image_paths:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            for p in image_paths:
                subprocess.Popen([opener, p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        say()
        say(dim("  rewriting with the trained 7B ..."))

        # Start every question from an empty prefix cache: design 64 and 65 share their long text, and a rewrite
        # computed on the other one's cached prefix came out different (Dec 8), so results depended on question order.
        rewriter.llm.reset_prefix_cache()
        t1 = time.time()
        (text, finish, ntok), = rewriter.rewrite([rewriter.make_input(q, instruction(s), data_dir, s)])
        t2 = time.time()
        query = text.strip() or query_text(q, captions, template)  # replace mode; an empty rewrite falls back
        vec = embedder.encode_queries([query], emb_cfg["query_instructions"][s])
        scores = retrievers[s].search([qid], vec, TOP_K)[qid]
        t3 = time.time()

        lines = wrap(text)
        shown = lines[: args.rewrite_lines]
        say(bold("Rewrite") + dim(f"   {ntok} tokens, {t2 - t1:.1f} s" + ("" if finish == "stop" else f", stopped: {finish}")))
        for line in shown:
            say(line)
        if len(lines) > len(shown):
            say(dim(f"  ... ({len(lines) - len(shown)} more lines)"))
        say()

        ranked = sorted(scores.items(), key=lambda x: (x[1], x[0]), reverse=True)
        top = []
        say(bold("Top 5 retrieved") + dim(f"   retrieval {t3 - t2:.2f} s"))
        for r, (doc_id, sc) in enumerate(ranked[:5], 1):
            is_gold = gold.get(doc_id, 0) > 0
            snippet = " ".join(doc_text(d["docs"].get(doc_id, {}), captions, template).split())
            snippet = snippet[:100] + ("..." if len(snippet) > 100 else "")
            tag = green(" GOLD ") if is_gold else "      "
            say(f"  {r}. {tag}{bold(doc_id)}  {dim(snippet)}")
            top.append({"rank": r, "doc_id": doc_id, "score": round(sc, 4), "gold": is_gold})
        say()

        ranks = {k: gold_rank(saved[s][k].get(qid, {}), gold) for k in SAVED}
        ranks["trained_live"] = gold_rank(scores, gold)
        say(bold("Gold document rank") + dim("   (1 = first result)"))
        say(f"  original query       {color_rank(ranks['original'])}")
        say(f"  untrained 7B rewrite {color_rank(ranks['untrained'])}")
        say(f"  trained 7B (live)    {color_rank(ranks['trained_live'])}")

        rec = {"type": "question", "subset": s, "query_id": qid, "query": q.get("text") or "", "images": image_paths,
               "rewrite": text, "rewrite_tokens": ntok, "finish_reason": finish, "rewrite_s": round(t2 - t1, 2),
               "retrieve_s": round(t3 - t2, 3), "top5": top, "gold_docs": sorted(gold),
               "gold_rank": {k: ranks[k] for k in ("original", "untrained", "trained_live", "trained_saved")}}
        results.append(rec)
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if i < len(questions) and not args.no_wait:
            say()
            wait_enter(dim("Press Enter for the next question "))

    say()
    rule("Done")
    hits = sum(r["gold_rank"]["trained_live"] == 1 for r in results)
    say(f"  gold at rank 1 for {hits}/{len(results)} questions with the live trained rewrite")
    say(dim("  these are selected examples, not the average result"))
    say(dim(f"  saved {jsonl_path.relative_to(REPO_ROOT)}"))
    say()
    shutdown(rewriter)
    return 0


def shutdown(rewriter) -> None:
    """Stop the vLLM engine explicitly, with a time limit: a Dec 7 test run hung in vLLM's own teardown."""
    def stop() -> None:
        try:
            rewriter.llm.llm_engine.engine_core.shutdown()
        except Exception:
            traceback.print_exc()  # goes to the log

    th = threading.Thread(target=stop, daemon=True)
    th.start()
    th.join(timeout=20)


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except KeyboardInterrupt:
        say("\nStopped.")
        code = 130
    except SystemExit as e:  # argparse has already printed its own message; ours are strings
        if isinstance(e.code, str):
            say(e.code)
        code = 0 if e.code is None else (e.code if isinstance(e.code, int) else 1)
    except BaseException:
        traceback.print_exc()  # full traceback to the log
        say(red("\nThe demo failed: ") + traceback.format_exc().strip().splitlines()[-1])
        if LOG_PATH:
            say(dim(f"  full output in {LOG_PATH}"))
    finally:
        for stream in (OUT, sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        os._exit(code)  # never wait on vLLM's background threads or subprocess
