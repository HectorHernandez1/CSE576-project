"""Chat-template content for a VLM from an MRMR-style record (text with `<image N>` placeholders + images).

Shared by the prompted rewriter (rewrite) and GRPO training (train), which may not import each other.
"""

from __future__ import annotations

from typing import Mapping

from .text_assembly import PLACEHOLDER_RE


def build_content(text: str | None, images: list[Mapping]) -> tuple[list[dict], list[int]]:
    """Chat-template content list interleaving text segments and image slots.

    Returns (content, image_numbers): `content` has {"type": "text"} and {"type": "image"} items, and
    `image_numbers` lists the 1-based record image numbers in the order of the image slots. Numbered
    `<image N>` placeholders put image N at that spot; a bare `<image>` takes the next unused image; images
    never referenced in the text are placed before the text so the model still sees them. A record with no
    images yields text only.
    """
    by_n = {int(img["n"]): img for img in images}
    text = text or ""
    body: list[dict] = []
    referenced: list[int] = []
    pos = 0
    for m in PLACEHOLDER_RE.finditer(text):
        if m.group(1):
            n = int(m.group(1))
        else:
            n = next((k for k in sorted(by_n) if k not in referenced), None)
        if n is None or n not in by_n or n in referenced:
            continue  # placeholder without a free image: stays literal text
        seg = text[pos : m.start()].strip()
        if seg:
            body.append({"type": "text", "text": seg})
        body.append({"type": "image"})
        referenced.append(n)
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        body.append({"type": "text", "text": tail})
    unreferenced = [n for n in sorted(by_n) if n not in referenced]
    content = [{"type": "image"} for _ in unreferenced] + body
    return content, unreferenced + referenced
