"""Image loading shared by the captioner (index) and the stage-1 rewriters (rewrite)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

MIN_SIDE = 56  # Qwen2-VL needs at least a 28x28 patch grid; upscale tiny images rather than crash


def load_image(path: Path) -> Image.Image:
    img = Image.open(path)
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        scale = MIN_SIDE / min(w, h)
        img = img.resize((max(MIN_SIDE, round(w * scale)), max(MIN_SIDE, round(h * scale))), Image.BICUBIC)
    return img
