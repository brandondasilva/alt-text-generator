"""Tests for output cleanup and length budgeting (``prompts`` module)."""

import pytest

from alt_text_generator.prompts import (
    CONDENSE_TEMPLATE,
    PROMPT_TEMPLATE,
    _length_rule,
    _limit_tokens,
    clean_text,
)


@pytest.mark.parametrize("raw, expected", [
    ("A red bicycle leans on a wall.", "A red bicycle leans on a wall."),
    ("A red bicycle leans on a wall", "A red bicycle leans on a wall."),
    ("<think>hmm</think>A dog runs.", "A dog runs."),
    ("<thinking>unterminated reasoning", ""),
    ("Alt text: A cat sleeps.", "A cat sleeps."),
    ("Description - A cat sleeps.", "A cat sleeps."),
    ("**A cat** sleeps on a `mat` #cozy", "A cat sleeps on a mat cozy."),
    ("A sunny beach 🌞 with waves.", "A sunny beach with waves."),
    ("A crowd cheers at a concert...", "A crowd cheers at a concert."),
    ("A crowd cheers at a concert\u2026", "A crowd cheers at a concert."),
    ("\u201cA quoted caption.\u201d", "A quoted caption."),
    ("  lots\n\nof   whitespace  ", "lots of whitespace."),
    ("Is it raining?", "Is it raining?"),
    ("", ""),
    (None, ""),
])
def test_clean_text(raw, expected):
    """Each kind of noise is removed and a final period is ensured."""
    assert clean_text(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("A beach \U0001F3D6\uFE0F with waves.", "A beach with waves."),            # variation selector
    ("Thumbs \U0001F44D\U0001F3FD up.", "Thumbs up."),                          # skin tone
    ("A family \U0001F468\u200D\U0001F469\u200D\U0001F467 waves.", "A family waves."),  # joined
    ("A \U0001F1E8\U0001F1E6 flag.", "A flag."),                                # regional indicators
    ("A \U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F flag.", "A flag."),
    ("Step 1\uFE0F\u20E3 is shown.", "Step is shown."),                         # keycap
    ("Sun \u2600\uFE0F and heart \u2764\uFE0F.", "Sun and heart."),              # symbols as emoji
    ("A star \u2B50 and clock \u231A.", "A star and clock."),
    ("Ends with a grin \U0001F600", "Ends with a grin."),                         # no space left before "."
])
def test_clean_text_strips_every_emoji_form(raw, expected):
    """No form of emoji survives, and no stray space or invisible character is left."""
    assert clean_text(raw) == expected


def test_clean_text_keeps_ordinary_symbols_and_scripts():
    """Plain symbols, accents and non-Latin scripts are not mistaken for emoji."""
    text = "Café sign, naïve art, 日本語 text, © 2024, arrows → and 100% — fine."
    assert clean_text(text) == text


def test_clean_text_never_shortens_body():
    """Long text is never cut; only a period is added."""
    body = "word " * 400
    assert clean_text(body) == body.strip() + "."


def test_prompt_is_not_photo_specific():
    """The prompt covers screenshots, charts and other graphics, not just photos."""
    assert "for an image" in PROMPT_TEMPLATE
    assert "not a photograph" in PROMPT_TEMPLATE


def test_prompts_forbid_emoji():
    """Both prompts tell the model, in a rule of its own, never to use emoji."""
    assert "Never use emoji or emoticons" in PROMPT_TEMPLATE
    assert "Never use emoji or emoticons" in CONDENSE_TEMPLATE


def test_length_rule():
    """The prompt asks for a character budget, or 2–3 sentences with no limit."""
    assert "125 characters or fewer" in _length_rule(125)
    assert "two or three complete sentences" in _length_rule(0)


@pytest.mark.parametrize("chars, tokens", [(0, 48), (60, 48), (125, 57), (300, 116)])
def test_limit_tokens(chars, tokens):
    """Token cap is chars/3 + 16 with a floor of 48."""
    assert _limit_tokens(chars) == tokens
