"""Caption images once, offline, with a small VLM served by vLLM's offline API.

Captions are cached in a JSONL keyed by the image's content hash (sha1 of the original bytes, as written
by mrmr_data), so identical images across documents and queries are captioned once and reruns resume.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable

from PIL import Image

from ..common.images import MIN_SIDE, load_image  # noqa: F401  (re-exported for callers)

log = logging.getLogger(__name__)


class CaptionCache:
    def __init__(self, path: Path):
        self.path = path
        self.captions: dict[str, str] = {}
        if path.exists():
            with open(path) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self.captions[rec["sha1"]] = rec["caption"]
        log.info("caption cache %s: %d entries", path, len(self.captions))

    def __contains__(self, sha1: str) -> bool:
        return sha1 in self.captions

    def get(self, sha1: str, default=None):
        return self.captions.get(sha1, default)

    def add_many(self, records: Iterable[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for rec in records:
                self.captions[rec["sha1"]] = rec["caption"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class VLLMCaptioner:
    def __init__(
        self,
        model: str,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 4096,
        max_pixels: int | None = None,
        seed: int = 0,
    ):
        # FlashInfer's sampling kernels are JIT-compiled and need an nvcc at least as new as torch's CUDA
        # (torch cu130 vs system nvcc 12.8 here); vLLM's torch sampler is fine for our workloads.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        mm_kwargs = {"max_pixels": max_pixels} if max_pixels else {}
        self.model = model
        self.prompt_text = prompt
        self.llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs=mm_kwargs,
            seed=seed,
        )
        processor = AutoProcessor.from_pretrained(model)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        self.prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.sampling = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
        log.info("vLLM captioner ready: %s, prompt=%r", model, prompt)

    def caption(self, images: list[Image.Image]) -> list[str]:
        inputs = [{"prompt": self.prompt, "multi_modal_data": {"image": im}} for im in images]
        outputs = self.llm.generate(inputs, self.sampling, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outputs]

    def caption_or_none(self, images: list[Image.Image]) -> list[str | None]:
        """Like `caption`, but an image the processor rejects (e.g. an aspect ratio over 200:1) gets None instead
        of failing the whole batch: the batch is retried one image at a time."""
        try:
            return list(self.caption(images))
        except ValueError as e:
            log.warning("batch of %d rejected by the processor (%s); captioning one at a time", len(images), str(e)[:120])
        out: list[str | None] = []
        for im in images:
            try:
                out.append(self.caption([im])[0])
            except ValueError as e:
                log.warning("skipping %dx%d image: %s", im.width, im.height, str(e)[:120])
                out.append(None)
        return out

    def caption_paths(
        self,
        items: list[tuple[str, Path]],
        cache: CaptionCache,
        batch_size: int = 64,
    ) -> int:
        """Caption (sha1, path) pairs not already cached; append to cache. Returns number captioned."""
        todo = [(sha1, p) for sha1, p in items if sha1 not in cache]
        log.info("%d images, %d already cached, %d to caption", len(items), len(items) - len(todo), len(todo))
        done = 0
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            images, kept = [], []
            for sha1, p in batch:
                try:
                    images.append(load_image(p))
                    kept.append((sha1, p))
                except Exception as e:
                    log.warning("skipping unreadable image %s: %s", p, e)
            if not images:
                continue
            captions = self.caption_or_none(images)
            cache.add_many(
                {"sha1": sha1, "path": str(p), "caption": c, "model": self.model, "prompt": self.prompt_text}
                for (sha1, p), c in zip(kept, captions) if c is not None
            )
            done += sum(c is not None for c in captions)
            log.info("captioned %d/%d", done, len(todo))
        return done
