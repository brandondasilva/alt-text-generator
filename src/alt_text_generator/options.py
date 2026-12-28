"""Reading the input payload and merging per-request options.

Attributes:
    PAYLOAD_URL_KEYS: JSON keys checked, in order, for the image URL.
    OPTION_SPEC: Options a JSON payload may set, mapped to
        ``(argparse attribute, type caster, minimum)``. A minimum of ``None``
        means the value is not clamped.
"""

from __future__ import annotations

import json
import sys

from .config import ENV
from .errors import ImageError

PAYLOAD_URL_KEYS = ("url", "image_url", "thumbnail", "value", "payload")


def parse_input(raw: str | None) -> tuple[str, dict]:
    """Split the raw input into an image URL and per-request options.

    Accepts either a bare URL string or one compact JSON object passed as a
    single token. Tolerates the token arriving wrapped in matching quotes, which
    some shell-spawning integrations add. For JSON input, the URL is taken from
    the first non-empty string among ``PAYLOAD_URL_KEYS``.

    Args:
        raw: The argv token or stdin text. May be ``None``.

    Returns:
        A ``(url, options)`` tuple. ``options`` is the whole JSON object (URL key
        included), or an empty dict for a bare URL. The URL is not validated here.

    Raises:
        ImageError: ``invalid_url`` if the input is empty, is malformed JSON,
            is JSON that isn't an object, or contains no usable URL.
    """
    text = (raw or "").strip()
    if not text:
        raise ImageError("invalid_url", "no payload received (expected a URL or a JSON object)")
    if text[:1] in ('"', "'") and text[-1:] == text[:1]:
        text = text[1:-1].strip()

    opts: dict = {}
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ImageError(
                "invalid_url", f"payload starts with '{{' but is not valid JSON — {exc}"
            ) from None
        if not isinstance(data, dict):
            raise ImageError("invalid_url", "JSON payload must be an object")
        opts = data
        text = next(
            (data[k].strip() for k in PAYLOAD_URL_KEYS
             if isinstance(data.get(k), str) and data[k].strip()),
            "",
        )

    if not text:
        raise ImageError("invalid_url", "payload contains no image URL")
    return text, opts


def read_payload() -> str | None:
    """Read the whole input from stdin when it is piped in.

    Only consulted when argv carries no URL, i.e. for ``echo ... | alt-text``.

    Returns:
        The stripped stdin text, or ``None`` if stdin is missing, is an
        interactive terminal, or is empty.
    """
    if sys.stdin is None or sys.stdin.isatty():
        return None
    return sys.stdin.read().strip() or None


# key -> (argparse attribute, caster, minimum). minimum=None means no clamping.
OPTION_SPEC = {
    "max_chars":   ("max_chars",   int,   0),
    "attempts":    ("attempts",    int,   1),
    "max_edge":    ("max_edge",    int,   64),
    "num_ctx":     ("num_ctx",     int,   1024),
    "timeout":     ("timeout",     float, 5),
    "model":       ("model",       str,   None),
    "host":        ("host",        str,   None),
    "keep_alive":  ("keep_alive",  str,   None),
    "num_predict": ("num_predict", int,   None),
}


def apply_options(args, opts: dict) -> None:
    """Resolve every option on ``args`` in place.

    Merge order: explicit CLI flag > payload value > environment > built-in
    default. Every argparse option defaults to ``None``, so an attribute that is
    still ``None`` means the flag was not given and a payload value may fill it.

    Payload values are cast to the option's type and raised to its minimum
    (``OPTION_SPEC``). A negative ``num_predict`` becomes ``-1`` (unlimited), and
    a ``max_chars`` of ``0``, ``"0"`` or any boolean means "no limit". A payload
    can turn ``dry_run`` on but never off.

    Args:
        args: Namespace from ``cli.parse_args``. Modified in place.
        opts: The options dict returned by ``parse_input``.

    Raises:
        ImageError: ``invalid_url`` if a payload value can't be converted to the
            option's type.
    """
    if opts.get("dry_run") is True:
        args.dry_run = True

    for key, (attr, caster, minimum) in OPTION_SPEC.items():
        if getattr(args, attr) is not None:      # explicit CLI flag -> wins outright
            continue
        if key not in opts or opts[key] is None or opts[key] == "":
            continue

        value = opts[key]
        if attr == "max_chars" and (isinstance(value, bool) or value in (0, "0")):
            args.max_chars = 0                   # explicit "no limit" for this request
            continue
        try:
            converted = caster(value)
        except (TypeError, ValueError):
            raise ImageError(
                "invalid_url", f"{key} must be a {caster.__name__}, got {value!r}"
            ) from None

        if attr == "num_predict":
            converted = -1 if converted < 0 else converted
        elif minimum is not None and converted < minimum:
            converted = minimum
        setattr(args, attr, converted)

    if isinstance(opts.get("context"), str) and args.context is None:
        args.context = opts["context"].strip()

    # env / default fallbacks for anything still unset
    args.max_chars = 0 if args.max_chars is None else max(0, args.max_chars)
    args.context = (args.context or "").strip()
    args.attempts = ENV["attempts"] if args.attempts is None else max(1, args.attempts)
    args.max_edge = ENV["max_edge"] if args.max_edge is None else args.max_edge
    args.num_ctx = ENV["num_ctx"] if args.num_ctx is None else args.num_ctx
    args.num_predict = ENV["num_predict"] if args.num_predict is None else args.num_predict
    args.timeout = ENV["timeout"] if args.timeout is None else args.timeout
    args.model = ENV["model"] if args.model is None else args.model
    args.host = ENV["host"] if args.host is None else str(args.host).rstrip("/")
    args.keep_alive = ENV["keep_alive"] if args.keep_alive is None else args.keep_alive
