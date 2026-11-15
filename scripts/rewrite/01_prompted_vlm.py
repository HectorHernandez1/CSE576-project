#!/usr/bin/env python
"""Prompted-VLM query rewriting baseline (row 2 of the main results table; MRMR §5.2 / Appendix F.3).

For every MRMR query the VLM sees the query images + text and writes a BRIGHT-style reasoning trace that
becomes the rewritten query. Output: results/rewrites/<model>/<subset>.jsonl with {"query_id", "text", ...},
which eval_stage2.py consumes via --rewrites. Resumable: existing query ids are skipped.

    uv run python scripts/rewrite/01_prompted_vlm.py --subset theorem --limit 5         # smoke run
    uv run python scripts/rewrite/01_prompted_vlm.py --model Qwen/Qwen2.5-VL-3B-Instruct --subset knowledge theorem negation design traffic
    # the untrained model with a named prompt variant (configs/index.yaml rewrite.prompt_variants), kept apart by --out-name:
    uv run python scripts/rewrite/01_prompted_vlm.py --model Qwen/Qwen2.5-VL-3B-Instruct --prompt-variant no_answer \
        --out-name Qwen2.5-VL-3B-Instruct.no_answer --subset knowledge theorem negation design traffic
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout, REPO_ROOT, model_slug, rewrite_template
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import query_text
from mmrqr.index.captioning import CaptionCache
from mmrqr.rewrite.anchor_guard import anchors_for_query, evidence_text, load_anchor_records
from mmrqr.rewrite.prompted_vlm import RewriteStore, VLLMRewriter

log = logging.getLogger("rewrite")


def main() -> None:
    p = common_parser(__doc__)
    p.add_argument("--model", default=None, help="VLM (default: first of config rewrite.models)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--out-dir", default=None, help="default: config rewrite.out_dir")
    p.add_argument("--out-name", default=None,
                   help="folder under --out-dir (default: the model's slug); name the prompt variant in it when scoring one")
    p.add_argument("--prompt-variant", default=None,
                   help="a named alternative to rewrite.prompt_template (config rewrite.prompt_variants, e.g. no_answer)")
    p.add_argument("--anchors", default=None, help="anchor JSONL directory from 04_build_anchors.py")
    p.add_argument("--captioner", default=None, help="caption cache used by the anchor_direct variant")
    args = p.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    rw = cfg["rewrite"]
    model = args.model or rw["models"][0]
    out_dir = Path(args.out_dir) if args.out_dir else Path(rw["out_dir"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir = out_dir / (args.out_name or model_slug(model))
    template = rewrite_template(cfg, args.prompt_variant)   # an unknown variant fails here, before the model loads

    guard_cfg = cfg.get("anchor_guard", {})
    direct = bool(args.prompt_variant and args.prompt_variant == guard_cfg.get("prompt_variant"))
    anchors_dir = REPO_ROOT / Path(args.anchors) if args.anchors else None
    if anchors_dir and not direct:
        p.error("--anchors requires the anchor_direct prompt variant")
    if direct and not args.out_name:
        p.error("use a separate --out-name for each anchor_direct experiment")
    if direct:
        captioner = args.captioner or cfg["captioning"]["model"]
        cache = CaptionCache(ArtifactLayout(artifacts_dir, captioner).captions_file)
        image_template = cfg["text_assembly"]["image_template"]

    work: list[tuple[str, list[dict], RewriteStore, str, dict[str, str] | None]] = []
    for subset in subsets:
        _, queries, _ = load_subset(data_dir, subset)
        if args.limit:
            queries = queries[: args.limit]
        store = RewriteStore(out_dir / f"{subset}.jsonl")
        if all(str(q["id"]) in store.done for q in queries):
            log.info("%s: all %d queries already rewritten", subset, len(queries))
            continue
        instruction = template.format(task=rw["tasks"][subset]).strip()
        query_instructions = None
        if direct:
            # Use the same captioned text that is checked at retrieval time.
            # The original query images are still sent to the VLM.
            originals = {str(q["id"]): query_text(q, cache.captions, image_template) for q in queries}
            queries = [dict(q, text=evidence_text(originals[str(q["id"])])) for q in queries]
            if anchors_dir:
                records = load_anchor_records(anchors_dir / f"{subset}.jsonl")
                query_instructions = {}
                for qid, original in originals.items():
                    anchors = anchors_for_query(records, qid, original)
                    keep = guard_cfg["preservation_prompt"].format(
                        anchors=json.dumps(anchors.prompt_values(), ensure_ascii=False)
                    )
                    query_instructions[qid] = instruction + "\n" + keep.strip()
        work.append((subset, queries, store, instruction, query_instructions))
    if not work:
        return

    rewriter = VLLMRewriter(
        model=model,
        max_new_tokens=args.max_new_tokens or (guard_cfg if direct else rw)["max_new_tokens"],
        temperature=(guard_cfg if direct else rw)["temperature"],
        gpu_memory_utilization=rw["gpu_memory_utilization"],
        max_model_len=rw["max_model_len"],
        max_pixels=rw.get("max_pixels"),
        max_images=rw.get("max_images", 8),
    )
    for subset, queries, store, instruction, query_instructions in work:
        t0 = time.time()
        n = rewriter.rewrite_subset(queries, instruction, data_dir, subset, store, batch_size=args.batch_size,
                                    query_instructions=query_instructions)
        log.info("%s: rewrote %d queries in %.0f s -> %s", subset, n, time.time() - t0, store.path)


if __name__ == "__main__":
    main()
