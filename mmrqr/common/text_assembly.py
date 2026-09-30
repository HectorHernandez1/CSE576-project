"""Turn an MRMR record (text with <image N> placeholders + image list) into plain text for a text model.

Each image is rendered through `image_template` (default "[Image {n}: {caption}]") at the position of its
placeholder. Placeholders are `<image N>` (numbered) or a bare `<image>`, which consumes images in order.
Images that have no placeholder in the text are appended at the end, in order. Images with no caption
available are rendered without one ("[Image N]") so the text still records that an image was there.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping

PLACEHOLDER_RE = re.compile(r"<image\s*(\d*)>", re.IGNORECASE)  # <image 2> or a bare <image>
DEFAULT_TEMPLATE = "[Image {n}: {caption}]"


def render_image(n: int, caption: str | None, template: str = DEFAULT_TEMPLATE) -> str:
    if caption:
        return template.format(n=n, caption=caption.strip())
    return f"[Image {n}]"


def assemble_text(
    text: str | None,
    images: Iterable[Mapping],
    captions: Mapping[str, str],
    template: str = DEFAULT_TEMPLATE,
) -> str:
    """Substitute captions into `text`.

    `images` are dicts with at least `n` (1-based image number) and `sha1` (caption cache key).
    `captions` maps sha1 -> caption.
    """
    images = list(images)
    by_n = {int(img["n"]): img for img in images}
    used: set[int] = set()
    unnumbered = iter(sorted(by_n))  # bare <image> placeholders take images in order

    def _sub(match: re.Match) -> str:
        if match.group(1):
            n = int(match.group(1))
        else:
            n = next((k for k in unnumbered if k not in used), None)
            if n is None:
                return match.group(0)
        img = by_n.get(n)
        if img is None:
            return match.group(0)  # placeholder with no image: leave as is
        used.add(n)
        return render_image(n, captions.get(img.get("sha1", "")), template)

    body = PLACEHOLDER_RE.sub(_sub, text or "")
    trailing = [
        render_image(int(img["n"]), captions.get(img.get("sha1", "")), template)
        for img in images
        if int(img["n"]) not in used
    ]
    parts = [p for p in [body.strip(), *trailing] if p]
    return " ".join(parts)


def query_text(record: Mapping, captions: Mapping[str, str], template: str = DEFAULT_TEMPLATE) -> str:
    return assemble_text(record.get("text"), record.get("images", []), captions, template)


def doc_text(record: Mapping, captions: Mapping[str, str], template: str = DEFAULT_TEMPLATE) -> str:
    return assemble_text(record.get("text"), record.get("images", []), captions, template)
