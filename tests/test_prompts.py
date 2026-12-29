"""Tests for output cleanup and length budgeting (``prompts`` module)."""

import pytest

from alt_text_generator.prompts import (
    ASCII_RULE,
    CONDENSE_TEMPLATE,
    PROMPT_TEMPLATE,
    _charset_rule,
    _length_rule,
    _limit_tokens,
    clean_text,
    to_ascii,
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


def test_clean_text_keeps_ordinary_symbols_and_scripts_with_unicode_allowed():
    """With Unicode allowed, symbols, accents and other scripts are not mistaken for emoji."""
    text = "Café sign, naïve art, 日本語 text, © 2024, arrows → and 100% — fine."
    assert clean_text(text, allow_unicode=True) == text


@pytest.mark.parametrize("raw, expected", [
    ("A barista\u2019s \u201cflat white\u201d.", 'A barista\'s "flat white".'),   # smart quotes
    ("Dogs \u2014 two of them \u2013 run.", "Dogs - two of them - run."),          # dashes
    ("Waiting\u2026 for the bus.", "Waiting... for the bus."),                   # ellipsis mid-text
    ("A caf\u00e9 in S\u00e3o Paulo, Z\u00fcrich style.", "A cafe in Sao Paulo, Zurich style."),
    ("Stra\u00dfe, \u00c6sir, \u00d8resund, \u0141\u00f3d\u017a.", "Strasse, AEsir, Oresund, Lodz."),
    ("Logo \u00a9 2024 and Brand\u2122.", "Logo (c) 2024 and BrandTM."),
    ("Price \u20ac5, \u00bd off, 3\u00d74 grid.", "Price EUR 5, 1/2 off, 3x4 grid."),
    ("It is 20\u00b0C.", "It is 20 degrees C."),
    ("Step 1 \u2192 step 2.", "Step 1 -> step 2."),
    ("Non\u00a0breaking\u2009space, soft\u00adhyphen.", "Non breaking space, softhyphen."),
    ("A sign reading \u65e5\u672c\u8a9e beside a road.", "A sign reading beside a road."),
])
def test_clean_text_is_ascii_by_default(raw, expected):
    """By default, every character is converted to readable ASCII or dropped."""
    out = clean_text(raw)
    assert out == expected
    assert out.isascii()


def test_to_ascii_never_leaks_non_ascii():
    """Every non-ASCII character below the surrogates, plus emoji planes, comes out as ASCII."""
    text = "".join(map(chr, [*range(0x80, 0xD800), *range(0x1F000, 0x1FB00)]))
    assert to_ascii(text).isascii()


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


def test_charset_rule():
    """The ASCII instruction is in the prompts only when Unicode isn't allowed."""
    assert _charset_rule(False) == ASCII_RULE and "plain ASCII" in ASCII_RULE
    assert _charset_rule(True) == ""
    assert "{charset_rule}" in PROMPT_TEMPLATE and "{charset_rule}" in CONDENSE_TEMPLATE


def test_length_rule():
    """The prompt asks for a character budget, or 2–3 sentences with no limit."""
    assert "125 characters or fewer" in _length_rule(125)
    assert "two or three complete sentences" in _length_rule(0)


@pytest.mark.parametrize("chars, tokens", [(0, 48), (60, 48), (125, 57), (300, 116)])
def test_limit_tokens(chars, tokens):
    """Token cap is chars/3 + 16 with a floor of 48."""
    assert _limit_tokens(chars) == tokens
