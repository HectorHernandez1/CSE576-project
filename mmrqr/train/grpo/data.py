"""Training examples for GRPO from a training set in the MRMR record layout: data/stackexchange or data/evqa
({train,dev}.jsonl, docs/training_set.md).

Each example carries what TRL's GRPOTrainer needs plus what the reward needs:

    prompt          chat messages with `{"type": "image"}` slots (filled by the trainer from `images`)
    images          image file paths, decoded lazily by `datasets.Image`
    example_id      record id, the key for the cached reward targets
    original_query  question text with image captions substituted: our no-rewrite query, the reward baseline
    answer          the reward's positive document (`data.target`): the record's answer as built (StackExchange: the
                    accepted answer; E-VQA: the gold Wikipedia section), or on E-VQA the Wikipedia title its gold id
                    carries (`title`), or that title above the section (`title_section`)

    source          only in a mixed run (`data.sources`, configs/grpo_sol_mix.yaml): the name of the training set the
                    example comes from; each source has its own `target` and its own share of the pool

The prompt is the v0 baseline prompt (BRIGHT's three steps under a task line), built with the same
`build_content` as the prompted rewriter so training and evaluation see identical inputs.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Mapping

from ...common.chat import build_content
from ...common.mrmr_data import read_jsonl
from ...common.text_assembly import DEFAULT_TEMPLATE, query_text

log = logging.getLogger(__name__)

TARGETS = ("section", "title", "title_section")
WIKI_ID_RE = re.compile(r"^WikiWeb_(.+)_(\d+)$")   # M2KR passage id: article title, then the section number


def wiki_title(answer_id) -> str:
    """'WikiWeb_Crotalus pyrrhus_6' -> 'Crotalus pyrrhus': the article a gold E-VQA section comes from (M2KR's passage
    id, kept in `answer.id` by mmrqr.train.evqa.make_record). StackExchange answer ids are integers and carry no title."""
    m = WIKI_ID_RE.match(str(answer_id))
    if not m:
        raise ValueError(f"answer id {answer_id!r} carries no Wikipedia title (expected WikiWeb_<title>_<n>): "
                         "data.target=title and title_section need the E-VQA training set")
    return m.group(1)


def target_text(answer: Mapping, target: str = "section") -> str:
    """The reward's positive document for one record under `data.target`."""
    if target not in TARGETS:
        raise ValueError(f"data.target must be one of {TARGETS}, got {target!r}")
    if target == "section":
        return answer["text"]
    title = wiki_title(answer["id"])
    return title if target == "title" else f"{title}\n\n{answer['text']}"


def make_example(
    rec: Mapping,
    data_dir: Path,
    captions: Mapping[str, str],
    instruction: str,
    image_template: str = DEFAULT_TEMPLATE,
    target: str = "section",
) -> dict:
    content, order = build_content(rec.get("text"), rec.get("images", []))
    content.append({"type": "text", "text": instruction})
    by_n = {int(img["n"]): img for img in rec.get("images", [])}
    return {
        "prompt": [{"role": "user", "content": content}],
        "images": [str(data_dir / by_n[n]["path"]) for n in order],
        "example_id": rec["id"],
        "original_query": query_text(rec, captions, image_template),
        "answer": target_text(rec["answer"], target),
    }


def load_examples(
    data_dir: Path,
    split: str,
    captions: Mapping[str, str],
    instruction: str,
    image_template: str = DEFAULT_TEMPLATE,
    max_images: int | None = None,
    limit: int | None = None,
    target: str = "section",
) -> list[dict]:
    recs = read_jsonl(data_dir / f"{split}.jsonl")
    out, skipped, uncaptioned = [], 0, 0
    for rec in recs:
        if max_images is not None and len(rec.get("images", [])) > max_images:
            skipped += 1
            continue
        if any(img["sha1"] not in captions for img in rec.get("images", [])):
            uncaptioned += 1
        out.append(make_example(rec, data_dir, captions, instruction, image_template, target))
        if limit is not None and len(out) >= limit:
            break
    log.info("%s: %d records -> %d examples (%d skipped for >%s images; %d with an uncaptioned image)",
             split, len(recs), len(out), skipped, max_images, uncaptioned)
    if uncaptioned:
        log.warning("%s: %d examples have images without captions; their original query reads '[Image N]'. "
                    "Run scripts/grpo/01_caption_train_images.py first.", split, uncaptioned)
    return out


def sample_examples(examples: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    """A fixed random sample of n examples (by example_id, so the same set on every machine), or all of them.

    A 300-step run consumes 600 questions; embedding all 70k answers for the reward costs 19 min with the 0.6B and
    hours with the 8B, so `data.train_sample` caps the pool at a few thousand while keeping every site represented.
    """
    if n is None or n >= len(examples):
        return examples
    import random

    order = sorted(examples, key=lambda e: e["example_id"])
    return random.Random(seed).sample(order, n)


def mix_counts(available: Mapping[str, int], shares: Mapping[str, float], size: int | None = None) -> dict[str, int]:
    """How many examples each source gives a mixed pool of `size` at the given shares (fractions that sum to 1).

    `size=None` is the largest pool the shares allow: the scarcest source is used whole (E-VQA's 7,000 questions at a
    share of 0.5 make a pool of 14,000 with 7,000 of StackExchange's 70,548). Mixing by share and not by natural
    proportion is the point: the two sets concatenated are 91% StackExchange. A size a source cannot fill is refused.
    """
    if set(available) != set(shares):
        raise ValueError(f"sources {sorted(available)} and shares {sorted(shares)} name different sets")
    if any(s <= 0 for s in shares.values()) or abs(sum(shares.values()) - 1.0) > 1e-6:
        raise ValueError(f"shares must be positive and sum to 1, got {dict(shares)}")
    if size is None:
        size = int(min(available[name] / shares[name] for name in shares) + 1e-9)
    counts = {name: int(round(shares[name] * size)) for name in shares}
    short = {name: f"{counts[name]} wanted, {available[name]} there" for name in shares if counts[name] > available[name]}
    if short:
        raise ValueError(f"a mixed pool of {size} at shares {dict(shares)} needs more examples than a source has: {short}")
    return counts


def mix_examples(pools: Mapping[str, list[dict]], shares: Mapping[str, float], size: int | None = None,
                 seed: int | None = 0) -> list[dict]:
    """One pool from several training sets at fixed shares, every example tagged with its `source`.

    Each source gives `mix_counts` examples: a fixed random sample (`sample_examples`, the same on every machine), or
    with `seed=None` its first ones in file order (the dev rule, as `data.max_dev` cuts a single set). The pool lists
    the sources one after the other in the order given; the trainer shuffles it with the run's seed, so the shares
    hold per step in expectation, not exactly. An id that two sources share is refused: the reward's targets are keyed
    by it.
    """
    counts = mix_counts({name: len(pool) for name, pool in pools.items()}, shares, size)
    out: list[dict] = []
    seen: dict[str, str] = {}
    for name, pool in pools.items():
        take = pool[: counts[name]] if seed is None else sample_examples(pool, counts[name], seed)
        for e in take:
            if e["example_id"] in seen:
                raise ValueError(f"example id {e['example_id']!r} is in both {seen[e['example_id']]} and {name}")
            seen[e["example_id"]] = name
            out.append({**e, "source": name})
    return out


def to_dataset(examples: list[dict]):
    """A `datasets.Dataset` whose `images` column decodes to PIL images on access."""
    from datasets import Dataset, Image, Sequence

    ds = Dataset.from_list(examples)
    return ds.cast_column("images", Sequence(Image()))
