"""Prompted (zero-shot) VLM query rewriting: the paper's test-time-scaling baseline (MRMR §5.2, App. F.3).

The VLM sees the query's images at the positions of their `<image N>` placeholders plus the query text, and
is asked for a reasoning trace in the BRIGHT style (identify the problem, reason about what the relevant
documents contain, draft an answer). The trace is the rewritten query. Outputs are written per subset to
JSONL {"query_id", "text", ...} and reruns resume from what is already on disk.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Mapping

from ..common.chat import build_content  # noqa: F401  (re-exported; lives in common so train can use it)
from ..common.images import load_image

log = logging.getLogger(__name__)


class RewriteStore:
    """Append-only JSONL of rewrites for one subset; existing query ids are skipped on rerun."""

    def __init__(self, path: Path):
        self.path = path
        self.done: set[str] = set()
        if path.exists():
            with open(path) as f:
                for line in f:
                    if line.strip():
                        self.done.add(str(json.loads(line)["query_id"]))
        log.info("rewrite store %s: %d entries", path, len(self.done))

    def add_many(self, records: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for rec in records:
                self.done.add(str(rec["query_id"]))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class VLLMRewriter:
    def __init__(
        self,
        model: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        gpu_memory_utilization: float = 0.75,
        max_model_len: int = 16384,
        max_pixels: int | None = None,
        max_images: int = 8,
        seed: int = 0,
    ):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # see index/captioning.py
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        mm_kwargs = {"max_pixels": max_pixels} if max_pixels else {}
        self.model = model
        self.llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": max_images},
            mm_processor_kwargs=mm_kwargs,
            seed=seed,
        )
        self.processor = AutoProcessor.from_pretrained(model)
        self.sampling = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, seed=seed)
        log.info("vLLM rewriter ready: %s (max_new_tokens=%d, max_model_len=%d)", model, max_new_tokens, max_model_len)

    def make_input(self, record: Mapping, instruction: str, data_dir: Path, subset: str) -> dict:
        content, order = build_content(record.get("text"), record.get("images", []))
        content.append({"type": "text", "text": instruction})
        messages = [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        by_n = {int(img["n"]): img for img in record.get("images", [])}
        images = [load_image(data_dir / subset / by_n[n]["path"]) for n in order]
        inp = {"prompt": prompt}
        if images:
            inp["multi_modal_data"] = {"image": images}
        return inp

    def rewrite(self, inputs: list[dict]) -> list[tuple[str, str, int]]:
        """(text, finish_reason, n_tokens) per input."""
        outputs = self.llm.generate(inputs, self.sampling, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason, len(o.outputs[0].token_ids)) for o in outputs]

    def rewrite_subset(
        self,
        queries: list[Mapping],
        instruction: str,
        data_dir: Path,
        subset: str,
        store: RewriteStore,
        batch_size: int = 32,
        query_instructions: Mapping[str, str] | None = None,
    ) -> int:
        todo = [q for q in queries if str(q["id"]) not in store.done]
        log.info("%s: %d queries, %d already rewritten, %d to do", subset, len(queries), len(queries) - len(todo), len(todo))
        done = 0
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            inputs, kept = [], []
            for q in batch:
                text_instruction = instruction if query_instructions is None else query_instructions[str(q["id"])]
                try:
                    inputs.append(self.make_input(q, text_instruction, data_dir, subset))
                    kept.append(q)
                except Exception as e:
                    log.warning("%s: skipping query %s: %s", subset, q["id"], e)
            if not inputs:
                continue
            outs = self.rewrite(inputs)
            store.add_many(
                {"query_id": str(q["id"]), "text": text, "model": self.model, "finish_reason": reason, "n_tokens": n}
                for q, (text, reason, n) in zip(kept, outs)
            )
            done += len(kept)
            truncated = sum(1 for _, r, _ in outs if r == "length")
            log.info("%s: rewritten %d/%d (%d hit max_new_tokens in this batch)", subset, done, len(todo), truncated)
        return done
