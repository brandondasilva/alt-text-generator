"""Prompt templates, length budgeting and output cleanup."""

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
    """Strip reasoning blocks, emoji, markdown, framing and any trailing ellipsis.
    Presentation only — the body is never shortened."""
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
    if max_chars > 0:
        return (f"- The complete description MUST be {max_chars} characters or fewer, "
                "counting spaces and punctuation. Write one or two complete sentences that fit "
                "inside that budget. Never exceed it and never trail off.")
    return ("- Write two or three complete sentences. "
            "Finish every sentence you start; never trail off.")


def _limit_tokens(max_chars: int) -> int:
    """Token ceiling derived from a character budget (~3 chars/token, plus slack).
    Only stops runaway output; overshoot is fixed by a condense pass, never a cut."""
    return max(48, int(max_chars / 3) + 16)
