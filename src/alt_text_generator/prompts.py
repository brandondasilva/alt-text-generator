"""Prompt templates, length budgeting and output cleanup.

Attributes:
    PROMPT_TEMPLATE: The main describe-this-image prompt. Placeholders:
        ``{length_rule}`` (from ``_length_rule``) and ``{extra}`` (an optional
        context-hint line, or empty).
    CONDENSE_TEMPLATE: Text-only prompt that rewrites an over-long draft.
        Placeholders: ``{max_chars}`` and ``{draft}``.
    THINK_RE: Matches ``<think>``/``<thinking>`` reasoning blocks, closed or not.
    PREFIX_RE: Matches a leading "Alt text:" / "Description -" style label.
    EMOJI_RE: Matches the emoji and pictograph code point ranges.
    ELLIPSIS_RE: Matches trailing "..." or "…" runs.
"""

from __future__ import annotations

import re

PROMPT_TEMPLATE = """You are writing alt text for a photograph that will be published on a website and social media.

Describe this image in plain, descriptive language following these rules:
- State what is actually visible: main subject, what it is doing, the setting, and notable details (colours, objects, text that is legible).
- Be specific and concrete. Do not be poetic or interpretive.
{length_rule}
- Never begin with "Image of", "Photo of", "Picture of", "A photograph showing" or similar framing.
- No hashtags, emoji, quotation marks, markdown, or trailing commentary.
- Do not invent names, locations, brands, or identities you cannot actually see.
{extra}
Return only the description, nothing else."""

CONDENSE_TEMPLATE = """Rewrite the alt text below so that the whole description fits in {max_chars} characters or fewer.

Draft:
{draft}

Rules:
- Produce one or two complete sentences that end with normal punctuation.
- The complete result MUST be {max_chars} characters or fewer, counting spaces and punctuation.
- Keep the most important visible details: main subject, action, setting.
- Plain descriptive language. No framing like "Image of", no hashtags, no emoji, no quotes.
- Do not add facts that are not in the draft.
Return only the rewritten description, nothing else."""


THINK_RE = re.compile(r"<think(?:ing)?>.*?(?:</think(?:ing)?>|$)", re.S | re.I)
PREFIX_RE = re.compile(r"^(?:alt[\s-]*text|image description|description)\s*[:\-]\s*", re.I)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
ELLIPSIS_RE = re.compile(r"(?:\s*(?:\.{3,}|\u2026))+$")


def clean_text(text: str) -> str:
    """Tidy a raw model reply into publishable alt text.

    Removes reasoning blocks, emoji, markdown symbols, curly quotes, a leading
    "Alt text:" style label, wrapping quotes and a trailing ellipsis, collapses
    whitespace, and adds a final period if the text doesn't end with ``.``,
    ``!`` or ``?``. This is presentation only: the description itself is never
    shortened.

    Args:
        text: The raw model output. May be ``None``.

    Returns:
        The cleaned text, or ``""`` if nothing usable remains.
    """
    text = THINK_RE.sub("", text or "")
    text = EMOJI_RE.sub("", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = " ".join(text.replace("\u201c", '"').replace("\u201d", '"').split())
    text = PREFIX_RE.sub("", text).strip()
    text = ELLIPSIS_RE.sub("", text).strip().strip('"\'').strip()
    if text and text[-1] not in ".!?":
        text += "."          # never leave a description ending mid-sentence
    return text


def _length_rule(max_chars: int) -> str:
    """Build the length instruction line for ``PROMPT_TEMPLATE``.

    Args:
        max_chars: Character budget, or ``0`` for no limit.

    Returns:
        A bullet line asking for text within ``max_chars`` characters, or for two
        or three complete sentences when there is no limit.
    """
    if max_chars > 0:
        return (f"- The complete description MUST be {max_chars} characters or fewer, "
                "counting spaces and punctuation. Write one or two complete sentences that fit "
                "inside that budget. Never exceed it and never trail off.")
    return ("- Write two or three complete sentences. "
            "Finish every sentence you start; never trail off.")


def _limit_tokens(max_chars: int) -> int:
    """Derive a generation token cap from a character budget.

    Assumes roughly 3 characters per token plus slack. The cap only stops
    runaway output; text that overshoots the budget is fixed by a condense pass,
    never by cutting it.

    Args:
        max_chars: Character budget (positive).

    Returns:
        ``max_chars / 3 + 16`` tokens, but never fewer than 48.
    """
    return max(48, int(max_chars / 3) + 16)
