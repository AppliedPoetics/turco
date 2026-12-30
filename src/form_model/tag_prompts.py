"""Versioned prompt variants for robust source-directory form tagging."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from form_model.questions import Question, QuestionOption, QuestionTriple
from form_model.tag_inference import PROMPT_VERSION, canonical_tag_question

PROMPT_VARIANTS = (
    'Does this poem have the source form or style tag "{tag}"?',
    'Is "{tag}" an appropriate form or style tag for this poem?',
    'Would you classify this poem as "{tag}"?',
    'Is this poem an example of "{tag}" poetry?',
    'True or false: this poem is associated with "{tag}".',
    'Does "{tag}" describe this poem\'s structure or style?',
)
CHOICE_PROMPT_VARIANTS = (
    "Which labels best fit this poem?",
    "Which of these form or style tags apply to this poem?",
    "Choose the correct form or style classification for this poem.",
)


def _rng(poem_text: str, *parts: Any) -> random.Random:
    digest = hashlib.sha256("\x1f".join((poem_text, *map(str, parts))).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _options(values: list[QuestionOption], rng: random.Random) -> tuple[QuestionOption, ...]:
    rng.shuffle(values)
    return tuple(values)


def noul_variant(
    poem_text: str,
    tag: str,
    positive: bool,
    *,
    variant: int,
    source: dict[str, Any],
) -> QuestionTriple:
    if variant == 0:
        base = canonical_tag_question(poem_text, tag)
        if variant >= len(PROMPT_VARIANTS):
            raise ValueError(f"Unknown prompt variant {variant}")
        text = base.question.text
        options = list(base.question.options)
    else:
        if variant >= len(PROMPT_VARIANTS):
            raise ValueError(f"Unknown prompt variant {variant}")
        display = tag.replace("-", " ")
        text = PROMPT_VARIANTS[variant].format(tag=display)
        options = [
            QuestionOption("true", "True", f'The poem has the source directory tag "{display}".'),
            QuestionOption("false", "False", f'The poem does not have the source directory tag "{display}".'),
        ]
    target = "true" if positive else "false"
    rng = _rng(poem_text, tag, target, variant)
    return QuestionTriple(
        poem_text,
        Question(
            key=f"source_tag_{tag.replace('-', '_')}",
            type="noul",
            text=text,
            options=_options(options, rng),
            criteria={"rule": "source_directory_tag", "tag": tag},
        ),
        {target: 1.0},
        {**source, "prompt_variant": variant, "prompt_version": PROMPT_VERSION},
    )


def choice_variant(
    poem_text: str,
    left: str,
    right: str,
    target: str,
    *,
    variant: int,
    source: dict[str, Any],
) -> QuestionTriple:
    if target not in {left, right, "both", "neither"}:
        raise ValueError(f"Invalid comparative target: {target}")
    if variant >= len(CHOICE_PROMPT_VARIANTS):
        raise ValueError(f"Unknown choice prompt variant {variant}")
    left_display = left.replace("-", " ")
    right_display = right.replace("-", " ")
    left_id = f"tag_{left.replace('-', '_')}"
    options = [
        QuestionOption(left_id, left_display, f'The poem has the source tag "{left_display}".'),
        QuestionOption(f"tag_{right.replace('-', '_')}", right_display, f'The poem has the source tag "{right_display}".'),
        QuestionOption("both", "Both", "Both source tags apply to this poem."),
        QuestionOption("neither", "Neither", "Neither source tag applies to this poem."),
    ]
    target_id = left_id if target == left else f"tag_{right.replace('-', '_')}" if target == right else target
    rng = _rng(poem_text, left, right, target, variant)
    return QuestionTriple(
        poem_text,
        Question(
            key="source_tag_choice",
            type="choice",
            text=CHOICE_PROMPT_VARIANTS[variant],
            options=_options(options, rng),
            criteria={"rule": "source_directory_tag_choice", "tags": [left, right]},
        ),
        {target_id: 1.0},
        {**source, "prompt_variant": variant, "prompt_version": PROMPT_VERSION},
    )
