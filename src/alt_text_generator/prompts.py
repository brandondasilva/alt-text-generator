"""Prompt templates, length budgeting and output cleanup.

Attributes:
    TARGETS: Where the alt text will be published, mapped to its ``Target``
        preset: ``"web"`` (the default) or ``"social"``.
    TARGET_CHOICES: Every accepted ``target`` value: each preset, plus ``"both"``.
    DEFAULT_TARGET: The target used when none is set.
    PROMPT_TEMPLATE: The main describe-this-image prompt. Placeholders:
        ``{intro}`` and ``{focus_rules}`` (from the target's preset),
        ``{length_rule}`` (from ``_length_rule``), ``{charset_rule}`` (from
        ``_charset_rule``) and ``{extra}`` (an optional context-hint line, or
        empty). Use ``build_prompt`` to fill it in.
    CONDENSE_TEMPLATE: Text-only prompt that rewrites an over-long draft.
        Placeholders: ``{max_chars}``, ``{charset_rule}`` and ``{draft}``.
    ASCII_RULE: The prompt line asking for plain ASCII output.
    ASCII_REPLACEMENTS: Characters with a sensible ASCII spelling that Unicode
        decomposition doesn't provide: typographic quotes, dashes and spaces,
        the ellipsis, common symbols, and letters such as ``ß`` and ``ø``.
    THINK_RE: Matches ``<think>``/``<thinking>`` reasoning blocks, closed or not.
    PREFIX_RE: Matches a leading "Alt text:" / "Description -" style label.
    EMOJI_RE: Matches emoji in all their forms: pictographs, symbols shown as
        emoji (``☀️``), keycaps (``1️⃣``), flags (regional-indicator pairs and
        tag sequences), skin-tone modifiers, and the invisible joiners and
        variation selectors that combine them.
    SPACE_BEFORE_PUNCT_RE: Matches whitespace left before punctuation, e.g. after
        an emoji at the end of a sentence was removed.
    ELLIPSIS_RE: Matches trailing "..." or "…" runs.
    COUNT_NOTE_RE: Matches a length note a model appends after the description,
        such as "(124 characters)", "[118 chars]", "- 98 characters" or
        "Character count: 120". Only a note at the very end matches, and only
        one naming characters, chars, letters or words.
    COUNT_NOTE_CUT_RE: Matches a bracketed length note anywhere, or a
        "Character count: 120" style note after a sentence. Everything from the
        note on is dropped, because a model that stops to state its count goes
        on to comment on it.
    SELF_TALK_RE: Matches a model thinking out loud after the description, from
        the first such sentence to the end: sentences starting "Wait", "Hmm",
        "Let me", "Note:", "Double-check", or "I need to" / "Let's" followed by
        a checking verb such as "recount" or "shorten". Only sentences after a
        complete one match, so a reply is never emptied.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    """A prompt preset for one place alt text gets published.

    Attributes:
        name: The target's name, e.g. ``"web"``.
        intro: The prompt's opening: who reads the alt text, and why.
        focus_rules: Bullet lines on what to emphasise for this audience.
        open_length: The length rule used when there is no character limit.
    """

    name: str
    intro: str
    focus_rules: str
    open_length: str


TARGETS = {
    "web": Target(
        name="web",
        intro=("You are writing alt text for an image on a web page. Screen reader users hear it in "
               "place of the image, so it must convey what the image shows as briefly as clarity allows."),
        focus_rules=(
            "- Lead with the most important content. Leave out decorative detail that adds nothing.\n"
            "- Include any text in the image that matters to understanding it, such as a sign, a chart "
            "title, or a label.\n"
            "- Be specific and concrete. Do not be poetic or interpretive."
        ),
        open_length="- Write one or two concise, complete sentences. Never trail off.",
    ),
    "social": Target(
        name="social",
        intro=("You are writing alt text for an image posted on social media. People who use screen "
               "readers, or who cannot load the image, rely on it to get what everyone else gets from "
               "the post."),
        focus_rules=(
            "- Describe the image more fully than you would for a web page: the subject, what is happening, "
            "the setting, and visible expressions, mood or humour.\n"
            "- Transcribe any legible text in full, such as the words in a meme, a screenshot or a sign.\n"
            "- Use a natural, conversational tone, but stay factual. Do not guess at anything you cannot see."
        ),
        open_length="- Write two to four complete sentences. Finish every sentence you start.",
    ),
}
TARGET_CHOICES = (*TARGETS, "both")
DEFAULT_TARGET = "web"

PROMPT_TEMPLATE = """{intro}

Describe this image in plain, descriptive language following these rules:
- State what is actually visible: main subject, what it is doing, the setting, and notable details (colours, objects, text that is legible).
- If it is not a photograph (for example a screenshot, chart, diagram, illustration, or meme), say what kind of image it is and convey its key content.
{focus_rules}
{length_rule}
- Never begin with "Image of", "Photo of", "Picture of", "A photograph showing" or similar framing.
- Never use emoji or emoticons, even if the image contains them; describe them in words if they matter.
{charset_rule}
- No hashtags, markdown, or trailing commentary, and do not wrap the description in quotation marks.
- Do not state the character or word count, and do not add notes or commentary about the description.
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
- Do not state the character or word count, and do not add notes or commentary about the description.
{charset_rule}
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

ASCII_RULE = ("- Write in plain ASCII only: straight quotes and apostrophes, hyphens instead of dashes, "
              "three dots instead of an ellipsis character, and letters without accents.")

ASCII_REPLACEMENTS = {
    **dict.fromkeys("\u2018\u2019\u201A\u201B\u2032\u00B4", "'"),     # ‘ ’ ‚ ‛ ′ ´
    **dict.fromkeys("\u201C\u201D\u201E\u201F\u2033\u00AB\u00BB", '"'),  # “ ” „ ‟ ″ « »
    **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043", "-"),  # dashes, minus
    **dict.fromkeys("\u00A0\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009"
                    "\u200A\u202F\u205F\u3000", " "),                    # unusual spaces
    **dict.fromkeys("\u200B\u200C\u2060\uFEFF\u00AD", ""),              # invisible characters
    "\u2026": "...", "\u2022": "-", "\u00B7": " ", "\u2044": "/",
    "\u00D7": "x", "\u00F7": "/", "\u00B1": "+/-", "\u00B0": " degrees ",
    "\u00A9": "(c)", "\u00AE": "(R)", "\u2122": "TM",
    "\u20AC": "EUR ", "\u00A3": "GBP ", "\u00A5": "JPY ", "\u00A2": "c",
    "\u2192": "->", "\u2190": "<-", "\u2194": "<->",
    "\u00DF": "ss", "\u00E6": "ae", "\u00C6": "AE", "\u0153": "oe", "\u0152": "OE",
    "\u00F8": "o", "\u00D8": "O", "\u0111": "d", "\u0110": "D", "\u0142": "l", "\u0141": "L",
    "\u00FE": "th", "\u00DE": "Th", "\u00F0": "d", "\u00D0": "D", "\u0131": "i",
}
_ASCII_TABLE = str.maketrans(ASCII_REPLACEMENTS)


def to_ascii(text: str) -> str:
    """Convert text to plain ASCII, keeping it as readable as possible.

    Typographic punctuation and common symbols are replaced with their usual
    ASCII spelling (``’`` -> ``'``, ``—`` -> ``-``, ``…`` -> ``...``, ``©`` ->
    ``(c)``), accents are removed (``café`` -> ``cafe``), and anything left
    without an ASCII equivalent, such as text in a non-Latin script, is
    dropped. Whitespace is not collapsed here.

    Args:
        text: Any text.

    Returns:
        The text with every character in the ASCII range.
    """
    text = text.translate(_ASCII_TABLE)
    text = unicodedata.normalize("NFKD", text).translate(_ASCII_TABLE)  # ½ -> 1⁄2 -> 1/2
    return "".join(ch for ch in text if ord(ch) < 128)


def _charset_rule(allow_unicode: bool) -> str:
    """Build the character-set instruction line for the prompts.

    Args:
        allow_unicode: Whether non-ASCII characters are allowed in the output.

    Returns:
        ``ASCII_RULE``, or ``""`` when Unicode is allowed.
    """
    return "" if allow_unicode else ASCII_RULE
ELLIPSIS_RE = re.compile(r"(?:\s*(?:\.{3,}|\u2026))+$")

_UNIT = r"(?:characters?|chars?|letters?|words?)"
_COUNT = (r"(?:about\s+|approx(?:\.|imately)?\s+|exactly\s+|~\s*)?\d+\s*" + _UNIT
          + r"(?:\s+(?:long|total|used|exactly|or\s+(?:fewer|less)|including\s+spaces))?")
COUNT_NOTE_RE = re.compile(
    r"\s*(?:"
    rf"[(\[]\s*{_COUNT}(?:\s*[,;/]\s*{_COUNT})*\s*[)\]]"                 # (124 characters), [20 words]
    rf"|\(?\s*(?:total\s+)?{_UNIT}(?:\s+count)?\s*[:=]\s*\d+\s*\)?"      # Character count: 120
    rf"|[-\u2013\u2014|]\s*{_COUNT}"                                       # - 98 characters
    rf"|(?<=[.!?])\s*{_COUNT}"                                              # A dog runs. 98 characters.
    r")\s*[.!?]?\s*$",
    re.I,
)
COUNT_NOTE_CUT_RE = re.compile(
    rf"\s*[(\[]\s*{_COUNT}(?:\s*[,;/]\s*{_COUNT})*\s*[)\]]"               # (125 characters exactly) ...
    rf"|(?<=[.!?])\s*(?:total\s+)?{_UNIT}(?:\s+count)?\s*[:=]\s*\d+",      # ... Character count: 120 ...
    re.I,
)
_CHECK_VERBS = (r"(?:re-?count|count|check|double-check|verify|ensure|make\s+sure|see|confirm|"
                r"shorten|trim|cut|revise|rewrite|adjust|fix|stay|keep|try)")
SELF_TALK_RE = re.compile(
    r"(?<=[.!?])\s+(?:"
    r"wait\b|hmm*\b|let\s+me\b|let\s+us\b"
    rf"|let'?s\s+{_CHECK_VERBS}\b|i\s+(?:need|have|want|should|must|will|'ll)\s+(?:to\s+)?{_CHECK_VERBS}\b"
    r"|i'll\s+" + _CHECK_VERBS + r"\b|double[\s-]check|re-?count|checking\b|counting\b"
    r"|note\s*:|(?:character|char|word)\s+count\b"
    r").*$",
    re.I,
)


def clean_text(text: str, *, allow_unicode: bool = False) -> str:
    """Tidy a raw model reply into publishable alt text.

    Removes reasoning blocks, emoji (the prompt forbids them, but small models
    don't always comply), markdown symbols, curly quotes, a leading
    "Alt text:" style label, a length note such as "(124 characters)" and any
    self-talk that follows the description ("Wait, let me recount..."),
    wrapping quotes and a trailing ellipsis, collapses whitespace, and adds a
    final period if the text doesn't end with ``.``, ``!`` or ``?``. Unless
    ``allow_unicode`` is set, the result is converted to plain ASCII with
    ``to_ascii``, because not every place alt text ends up handles other
    characters. Only text that isn't part of the description is removed: the
    description itself is never shortened.

    Args:
        text: The raw model output. May be ``None``.
        allow_unicode: Keep non-ASCII characters (accents, other scripts,
            typographic punctuation) instead of converting them.

    Returns:
        The cleaned text, or ``""`` if nothing usable remains.
    """
    text = THINK_RE.sub("", text or "")
    text = EMOJI_RE.sub("", text)
    text = re.sub(r"[*_`#>]+", "", text)
    if not allow_unicode:
        text = to_ascii(text)        # after markdown removal, so "->" from "→" survives
    text = " ".join(text.replace("\u201c", '"').replace("\u201d", '"').split())
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = PREFIX_RE.sub("", text).strip()
    cut = COUNT_NOTE_CUT_RE.search(text)
    if cut and cut.start() > 0:
        text = text[:cut.start()].strip()       # the note and the commentary after it
    text = SELF_TALK_RE.sub("", text).strip()
    text = COUNT_NOTE_RE.sub("", text).strip()
    text = ELLIPSIS_RE.sub("", text).strip().strip('"\'').strip()
    if text and text[-1] not in ".!?":
        text += "."          # never leave a description ending mid-sentence
    return text


def targets_for(target: str) -> list[str]:
    """Expand a ``target`` setting into the presets to generate, in output order.

    Args:
        target: ``"web"``, ``"social"`` or ``"both"``.

    Returns:
        The preset names: one, or ``["web", "social"]`` for ``"both"``.
    """
    return list(TARGETS) if target == "both" else [target]


def build_prompt(target: str, *, max_chars: int, allow_unicode: bool, context: str = "") -> str:
    """Fill in ``PROMPT_TEMPLATE`` for one target.

    Args:
        target: A key of ``TARGETS``.
        max_chars: Character budget, or ``0`` for no limit.
        allow_unicode: Whether non-ASCII characters are allowed in the output.
        context: An optional hint about the image, e.g. ``"concert photography"``.

    Returns:
        The complete prompt.
    """
    preset = TARGETS[target]
    hint = f"- Context hint: {context.strip()}.\n" if context.strip() else ""
    return PROMPT_TEMPLATE.format(
        intro=preset.intro, focus_rules=preset.focus_rules,
        length_rule=_length_rule(max_chars, target), charset_rule=_charset_rule(allow_unicode), extra=hint,
    )


def _length_rule(max_chars: int, target: str = DEFAULT_TARGET) -> str:
    """Build the length instruction line for ``PROMPT_TEMPLATE``.

    Args:
        max_chars: Character budget, or ``0`` for no limit.
        target: A key of ``TARGETS``, whose ``open_length`` is used with no limit.

    Returns:
        A bullet line asking for text within ``max_chars`` characters, or the
        target's own length rule when there is no limit.
    """
    if max_chars > 0:
        return (f"- The complete description MUST be {max_chars} characters or fewer, "
                "counting spaces and punctuation. Write one or two complete sentences that fit "
                "inside that budget. Never exceed it and never trail off.")
    return TARGETS[target].open_length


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
