#!/usr/bin/env python
"""Prepare per-query evidence anchors on CPU for direct guarded rewriting."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from mmrqr.common.cli import common_parser, resolve
from mmrqr.common.config import ArtifactLayout, REPO_ROOT
from mmrqr.common.mrmr_data import load_subset
from mmrqr.common.text_assembly import doc_text, query_text
from mmrqr.index.captioning import CaptionCache
from mmrqr.index.indexing import tokenize
from mmrqr.rewrite.anchor_guard import document_frequencies, evidence_text, query_sha256, select_anchors

log = logging.getLogger("anchors")


def main() -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--out-dir", required=True, help="directory for per-subset anchor JSONL")
    parser.add_argument("--captioner", default=None)
    parser.add_argument("--ner-model", default=None, help="installed spaCy English NER model or model path")
    args = parser.parse_args()
    cfg, subsets, data_dir, artifacts_dir = resolve(args)
    settings = cfg["anchor_guard"]
    model = args.ner_model or settings["ner_model"]
    try:
        import spacy
        nlp = spacy.load(model)
    except (ImportError, OSError) as error:
        parser.error(f"{error}; see docs/anchor_guard.md for the optional CPU NER setup")
    if "ner" not in nlp.pipe_names and "entity_ruler" not in nlp.pipe_names:
        parser.error(f"{model} does not have an entity recognition component")

    captioner = args.captioner or cfg["captioning"]["model"]
    cache = CaptionCache(ArtifactLayout(artifacts_dir, captioner).captions_file)
    template = cfg["text_assembly"]["image_template"]
    stemmer = cfg["index"]["bm25"]["stemmer"]

    def analyze(texts: list[str]) -> list[list[str]]:
        return tokenize(texts, stemmer_lang=stemmer, return_ids=False)

    out = REPO_ROOT / Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for subset in subsets:
        corpus, queries, _ = load_subset(data_dir, subset)
        if args.limit:
            queries = queries[:args.limit]
        missing = sum(1 for row in (*corpus, *queries) for image in row["images"] if image["sha1"] not in cache)
        if missing:
            log.warning("%s: %d document or query images have no cached caption", subset, missing)
        count, df = document_frequencies((doc_text(d, cache.captions, template) for d in corpus), analyze)
        originals = [query_text(q, cache.captions, template) for q in queries]
        docs = nlp.pipe(evidence_text(text) for text in originals)
        rows = []
        for query, original, doc in zip(queries, originals, docs, strict=True):
            anchors = select_anchors(original, count, df, analyze, (ent.text for ent in doc.ents),
                                     idf_threshold=settings["idf_threshold"])
            rows.append({"query_id": str(query["id"]), "source_sha256": query_sha256(original),
                         "anchors": asdict(anchors)})
        path = out / f"{subset}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        metadata = {
            "subset": subset, "n_documents": count, "n_queries": len(rows),
            "captioner": captioner, "bm25_stemmer": stemmer,
            "idf_threshold": settings["idf_threshold"], "ner_model": model,
            "ner_model_version": nlp.meta.get("version"), "spacy_version": spacy.__version__,
        }
        (out / f"{subset}.meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        log.info("%s: %d query anchor records from %d documents -> %s", subset, len(rows), count, path)


if __name__ == "__main__":
    main()
