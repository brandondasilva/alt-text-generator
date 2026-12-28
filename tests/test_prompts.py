"""Tests for output cleanup and length budgeting (``prompts`` module)."""

import pytest

from alt_text_generator.prompts import _length_rule, _limit_tokens, clean_text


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


@pytest.mark.xfail(strict=True, reason="known bug: U+FE0F variation selector survives emoji removal")
def test_clean_text_strips_emoji_variation_selector():
    """Emoji followed by U+FE0F should leave nothing behind (known bug)."""
    assert clean_text("A beach \U0001F3D6\uFE0F with waves.") == "A beach with waves."


def test_clean_text_never_shortens_body():
    """Long text is never cut; only a period is added."""
    body = "word " * 400
    assert clean_text(body) == body.strip() + "."


def test_length_rule():
    """The prompt asks for a character budget, or 2–3 sentences with no limit."""
    assert "125 characters or fewer" in _length_rule(125)
    assert "two or three complete sentences" in _length_rule(0)


@pytest.mark.parametrize("chars, tokens", [(0, 48), (60, 48), (125, 57), (300, 116)])
def test_limit_tokens(chars, tokens):
    """Token cap is chars/3 + 16 with a floor of 48."""
    assert _limit_tokens(chars) == tokens
