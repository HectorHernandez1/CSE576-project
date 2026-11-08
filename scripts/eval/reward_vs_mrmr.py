#!/usr/bin/env python
"""Does a candidate GRPO reward agree with MRMR? Scored offline on rewrites we already have.

For every scored rewriter (the untrained 3B and each GRPO run with results/grpo/<run>/rewrites/merged/) and every
MRMR query, compute the reward the trainer would have paid for that rewrite under an embedder: the cosine of the
rewrite to the query's gold documents minus the cosine of the original query (question + captions) to them, the
"embedding gain" of `mmrqr.train.grpo.reward`. Compare it with what MRMR says about the same rewrite: its nDCG@10
under the 8B retriever (from the run's metrics.json) minus the original query's nDCG@10.

    uv run python scripts/eval/reward_vs_mrmr.py --embedder Qwen/Qwen3-Embedding-8B --subset knowledge design
    uv run python scripts/eval/reward_vs_mrmr.py --embedder Qwen/Qwen3-Embedding-0.6B --subset knowledge design
    uv run python scripts/eval/reward_vs_mrmr.py --embedder Qwen/Qwen3-Embedding-0.6B --rewrite-part draft \
        --out results/reward_check/Qwen3-Embedding-0.6B.draft.json

`--rewrite-part` pays the reward for a part of each rewrite instead of the whole: `answer`, the text inside
`<answer> … </answer>` (rewrites of the think_answer prompt); `draft`, the text after the last "(3)" of a BRIGHT-prompt
rewrite, the drafted answer. `draft` is the offline check of the think_answer lever (docs/evqa_tuning.md step 6): what
the reward would see if only the answer part of the rewrites we already have were the query, against the MRMR
nDCG the whole rewrites earned (the nDCG of the part itself is not measured; this is the reward side of the check).

Prints, per subset: for each rewriter its mean reward gain and mean nDCG gain; the Spearman correlation across
queries between the two (does the reward know which rewrites helped?); and across rewriters, whether the reward
orders the runs the way MRMR does. A reward that fails the second test will train the wrong thing however long it
runs (runs 4, 7, 8, 9 and 13). Needs the MRMR data, captions and (for the metric) the 8B evaluations under results/.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mmrqr.common.answer_tags import answer_part  # noqa: E402
from mmrqr.common.config import REPO_ROOT, ArtifactLayout, load_config, model_slug  # noqa: E402
from mmrqr.common.evaluation import load_qrels, spearman  # noqa: E402
from mmrqr.common.mrmr_data import load_subset  # noqa: E402
from mmrqr.common.text_assembly import doc_text, query_text  # noqa: E402
from mmrqr.index.captioning import CaptionCache  # noqa: E402
from mmrqr.rewrite.rewrites import load_rewrites  # noqa: E402

log = logging.getLogger("reward_vs_mrmr")
METRIC_RETRIEVER = "dense-Qwen3-Embedding-8B"
REWRITE_PARTS = ("whole", "answer", "draft")
DRAFT_RE = re.compile(r"\(3\)[*\s]*(?:draft(?:ed)?\s+(?:an\s+)?answer)?[*:.\s]*", re.I)   # "(3)", "(3) Draft an answer:", "**(3) Draft an answer**"


def draft_part(text: str | None) -> str | None:
    """The drafted answer of a BRIGHT-prompt rewrite: what follows the last "(3)" marker (and its "Draft an answer:"
    label when present); None when the rewrite has no third step. The proxy for the think_answer format's <answer>."""
    text = text or ""
    hits = list(DRAFT_RE.finditer(text))
    if not hits:
        return None
    return text[hits[-1].end():].strip() or None


def rewrite_part(text: str | None, part: str) -> str | None:
    if part == "whole":
        return text
    return answer_part(text) if part == "answer" else draft_part(text)


def rewriters(results_dir: Path, subset: str) -> dict[str, Path]:
    """name -> directory holding <subset>.jsonl and eval-replace/<subset>/<retriever>/metrics.json."""
    out = {}
    for d in sorted((results_dir / "rewrites").glob("*")):
        if (d / f"{subset}.jsonl").exists() and (d / "eval-replace" / subset / METRIC_RETRIEVER / "metrics.json").exists():
            out[f"untrained {d.name}"] = d
    for d in sorted((results_dir / "grpo").glob("*/rewrites/merged")):
        if (d / f"{subset}.jsonl").exists() and (d / "eval-replace" / subset / METRIC_RETRIEVER / "metrics.json").exists():
            out[d.parents[1].name] = d
    return out


def per_query_ndcg(metrics_file: Path) -> dict[str, float]:
    m = json.loads(metrics_file.read_text())
    return {q: float(v["ndcg_cut_10"]) for q, v in m["per_query"].items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-8B", help="the candidate reward embedder")
    p.add_argument("--subset", nargs="+", default=["knowledge", "design"])
    p.add_argument("--instruction", default="Retrieve relevant documents that help answer the question.",
                   help="the reward's query instruction (configs/grpo.yaml reward.instruction)")
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--only", nargs="*", default=None, help="rewriter names to include (default: every scored one)")
    p.add_argument("--rewrite-part", choices=REWRITE_PARTS, default="whole",
                   help="pay the reward for this part of each rewrite (answer: <answer> tags; draft: after the last (3))")
    p.add_argument("--out", default=None, help="write the per-rewriter table as JSON here")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(None)
    data_dir = Path(cfg["paths"]["mrmr_dir"]) if "mrmr_dir" in cfg["paths"] else REPO_ROOT / "data" / "mrmr"
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    if not artifacts_dir.is_absolute():
        artifacts_dir = REPO_ROOT / artifacts_dir
    results_dir = Path(cfg["paths"]["results_dir"])
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    layout = ArtifactLayout(artifacts_dir, cfg["captioning"]["model"], None)
    cache = CaptionCache(layout.captions_file)
    template = cfg["text_assembly"]["image_template"]

    from mmrqr.common.embedding import Qwen3Embedder

    emb = Qwen3Embedder(args.embedder, max_length=args.max_length, batch_size=args.batch_size)
    report: dict[str, dict] = {}
    for subset in args.subset:
        corpus, queries, qrels_path = load_subset(data_dir, subset)
        qrels = load_qrels(qrels_path)
        docs = {d["id"]: d for d in corpus}
        qids = [q["id"] for q in queries if q["id"] in qrels]
        gold = {q: [d for d, s in qrels[q].items() if s > 0 and d in docs] for q in qids}
        qids = [q for q in qids if gold[q]]
        gold_ids = sorted({d for q in qids for d in gold[q]})
        log.info("%s: %d queries, %d gold documents to embed", subset, len(qids), len(gold_ids))
        gold_emb = dict(zip(gold_ids, emb.encode_docs([doc_text(docs[d], cache.captions, template) for d in gold_ids])))
        qrec = {q["id"]: q for q in queries}
        originals = {q: query_text(qrec[q], cache.captions, template) for q in qids}
        orig_vec = dict(zip(qids, emb.encode_queries([originals[q] for q in qids], args.instruction)))

        def gold_cos(q, vec):
            g = np.stack([gold_emb[d] for d in gold[q]])
            return float(np.mean(g @ vec))

        base_cos = {q: gold_cos(q, orig_vec[q]) for q in qids}
        base_metrics = results_dir / layout.captioner / subset / METRIC_RETRIEVER / "metrics.json"
        base_ndcg = per_query_ndcg(base_metrics) if base_metrics.exists() else {}
        if not base_ndcg:
            log.warning("%s: no original-query metrics at %s; nDCG gains are absolute nDCG", subset, base_metrics)

        rows = {}
        for name, d in rewriters(results_dir, subset).items():
            if args.only and not any(o in name for o in args.only):
                continue
            rw = {q: (rewrite_part(t, args.rewrite_part) or "") for q, t in load_rewrites(d / f"{subset}.jsonl").items()}
            ndcg = per_query_ndcg(d / "eval-replace" / subset / METRIC_RETRIEVER / "metrics.json")
            use = [q for q in qids if rw.get(q, "").strip() and q in ndcg]
            if args.rewrite_part != "whole":
                log.info("%s / %s: %d of %d rewrites have a %s part", subset, name, len(use), len(qids), args.rewrite_part)
            vecs = emb.encode_queries([rw[q] for q in use], args.instruction)
            gain = [gold_cos(q, v) - base_cos[q] for q, v in zip(use, vecs)]
            dn = [ndcg[q] - base_ndcg.get(q, 0.0) for q in use]
            rows[name] = {"n": len(use), "reward_gain": float(np.mean(gain)), "ndcg10": float(np.mean([ndcg[q] for q in use])),
                          "ndcg10_gain": float(np.mean(dn)), "spearman_per_query": spearman(gain, dn),
                          "sign_agreement": float(np.mean([(g > 0) == (x > 0) for g, x in zip(gain, dn) if x != 0] or [float("nan")]))}
        names = list(rows)
        order = spearman([rows[n]["reward_gain"] for n in names], [rows[n]["ndcg10"] for n in names])
        report[subset] = {"rewriters": rows, "spearman_across_rewriters": order}

        print(f"\n== {subset}: reward = {args.embedder} cosine gain to the gold documents ({args.rewrite_part} rewrite); "
              f"metric = nDCG@10 under {METRIC_RETRIEVER}")
        print(f"{'rewriter':34} {'n':>5} {'reward gain':>12} {'nDCG@10':>8} {'nDCG gain':>10} {'rho/query':>10} {'sign agree':>11}")
        for n in sorted(names, key=lambda n: -rows[n]["ndcg10"]):
            r = rows[n]
            print(f"{n:34} {r['n']:5d} {r['reward_gain']:+12.4f} {100 * r['ndcg10']:8.1f} {100 * r['ndcg10_gain']:+10.1f} "
                  f"{r['spearman_per_query']:10.3f} {r['sign_agreement']:11.2f}")
        print(f"Spearman across rewriters (mean reward gain vs nDCG@10): {order:+.3f}   (+1 = the reward orders the runs as MRMR does)")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
