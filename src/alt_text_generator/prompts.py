"""Prompt templates, length budgeting and output cleanup.

Attributes:
    PROMPT_TEMPLATE: The main describe-this-image prompt. Placeholders:
        ``{length_rule}`` (from ``_length_rule``) and ``{extra}`` (an optional
        context-hint line, or empty).
    CONDENSE_TEMPLATE: Text-only prompt that rewrites an over-long draft.
        Placeholders: ``{max_chars}`` and ``{draft}``.
    THINK_RE: Matches ``<think>``/``<thinking>`` reasoning blocks, closed or not.
    PREFIX_RE: Matches a leading "Alt text:" / "Description -" style label.
    EMOJI_RE: Matches emoji in all their forms: pictographs, symbols shown as
        emoji (``☀️``), keycaps (``1️⃣``), flags (regional-indicator pairs and
        tag sequences), skin-tone modifiers, and the invisible joiners and
        variation selectors that combine them.
    SPACE_BEFORE_PUNCT_RE: Matches whitespace left before punctuation, e.g. after
        an emoji at the end of a sentence was removed.
    ELLIPSIS_RE: Matches trailing "..." or "…" runs.
"""

from __future__ import annotations

import re

PROMPT_TEMPLATE = """You are writing alt text for an image that will be published on a website and social media.

Describe this image in plain, descriptive language following these rules:
- State what is actually visible: main subject, what it is doing, the setting, and notable details (colours, objects, text that is legible).
- If it is not a photograph (for example a screenshot, chart, diagram, illustration, or meme), say what kind of image it is and convey its key content.
- Be specific and concrete. Do not be poetic or interpretive.
{length_rule}
- Never begin with "Image of", "Photo of", "Picture of", "A photograph showing" or similar framing.
- Never use emoji or emoticons, even if the image contains them; describe them in words if they matter.
- No hashtags, quotation marks, markdown, or trailing commentary.
- Do not invent names, locations, brands, or identities you cannot actually see.
{extra}
Return only the description, nothing else."""

CONDENSE_TEMPLATE = """Rewrite the alt text below so that the whole description fits in {max_chars} characters or fewer.

Draft:
{draft}

Rules:
- Produce one or two complete sentences that end with normal punctuation.
- The complete result MUST be {max_chars} characters or fewer, counting spaces and punctuation.
- Keep the most important visible details: main subject, action, setting, and the kind of image if the draft names it (e.g. screenshot, chart).
- Plain descriptive language. No framing like "Image of", no hashtags, no quotes.
- Never use emoji or emoticons.
- Do not add facts that are not in the draft.
Return only the rewritten description, nothing else."""


THINK_RE = re.compile(r"<think(?:ing)?>.*?(?:</think(?:ing)?>|$)", re.S | re.I)
PREFIX_RE = re.compile(r"^(?:alt[\s-]*text|image description|description)\s*[:\-]\s*", re.I)
EMOJI_RE = re.compile(
    r"[0-9#*]\uFE0F?\u20E3"                  # keycap sequences: 1️⃣ #️⃣ *️⃣
    r"|[^\s]\uFE0F"                          # any character forced into emoji style (©️ ↔️ ☀️)
    r"|[\U0001F000-\U0001FAFF]"              # pictographs, emoticons, transport, flags' regional
                                             # indicators, skin tones, extended symbols
    r"|[\u2600-\u27BF]"                      # miscellaneous symbols and dingbats
    r"|[\u2B05-\u2B07\u2B1B\u2B1C\u2B50\u2B55]"  # ⬅ ⬆ ⬇ ⬛ ⬜ ⭐ ⭕
    r"|[\u231A\u231B\u2328\u23CF\u23E9-\u23FA]"  # ⌚ ⌛ ⌨ ⏏ ⏩-⏺
    r"|[\u203C\u2049\u2139\u24C2\u25AA\u25AB\u25B6\u25C0\u25FB-\u25FE]"
    r"|[\u2934\u2935\u3030\u303D\u3297\u3299]"
    r"|[\U000E0020-\U000E007F]"              # tag characters (subdivision flags)
    r"|[\u200D\uFE0E\uFE0F\u20E3]"           # joiners and selectors left over
)
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
ELLIPSIS_RE = re.compile(r"(?:\s*(?:\.{3,}|\u2026))+$")


def clean_text(text: str) -> str:
    """Tidy a raw model reply into publishable alt text.

    Removes reasoning blocks, emoji (the prompt forbids them, but small models
    don't always comply), markdown symbols, curly quotes, a leading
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
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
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
