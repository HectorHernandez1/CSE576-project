"""`<think> … </think><answer> … </answer>`: the output format of the `think_answer` prompt variant (configs/index.yaml
`rewrite.prompt_variants`; review/ablations.md 5.3, WikiSeeker's Refiner).

Under that format only the answer part is the query: the reward embeds it (`reward.completion_part: answer`,
mmrqr.train.grpo.reward) and the retriever gets it (`eval_stage2.py --rewrite-part answer`, mmrqr.rewrite.rewrites).
A completion without a closed `<answer>` pair has no query: the reward pays `reward.empty_completion_reward`, the
evaluation falls back to the original query. Lives in `common` because `train` and `rewrite` never import each other.
"""

from __future__ import annotations

import re

PARTS = ("whole", "answer")
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)


def answer_part(text: str | None) -> str | None:
    """The text inside the first closed `<answer> … </answer>` pair, stripped; None when the tags are missing or unclosed."""
    m = ANSWER_RE.search(text or "")
    return m.group(1).strip() if m else None


def completion_part(text: str | None, part: str = "whole") -> str | None:
    """`text` for part `whole`; its answer part (or None) for part `answer`."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    return text if part == "whole" else answer_part(text)
