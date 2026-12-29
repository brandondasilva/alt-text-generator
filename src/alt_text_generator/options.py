"""Reading the input payload and merging per-request options.

Attributes:
    PAYLOAD_SOURCE_KEYS: JSON keys checked, in order, for the image source (a
        URL, file path, ``file://`` URL or ``data:`` URL).
    STDIN_SLACK_BYTES: Extra stdin allowance on top of twice the image size cap,
        so a JSON payload carrying a base64 ``data:`` URL of a full-size image
        still fits.
    OPTION_SPEC: Options a JSON payload may set, mapped to
        ``(argparse attribute, type caster, minimum)``. A minimum of ``None``
        means the value is not clamped. Minimums also apply to CLI flags.
    CHAR_LIMITS: The character-limit options, for which ``0`` or a boolean in
        a payload means "no limit".
    LOCKED_WHEN_BLOCKING: Options a payload may not set while private URLs are
        blocked, because they would let the payload choose where requests go.
        The same options are refused whenever an API key is configured, so a
        payload can never send the key to a server of its choosing.

Security settings (``block_private_urls``, ``block_local_files``) can only be
turned on by a CLI flag or environment variable, never by the payload: the
payload is the part of the input that may come from someone else. For the same
reason a payload can't supply an API key.
"""

from __future__ import annotations

import json
import sys

from .config import ENV_VARS, env_value, mb_to_bytes, normalize_host
from .errors import ImageError
from .prompts import TARGET_CHOICES
from .providers import get_provider

PAYLOAD_SOURCE_KEYS = ("url", "image_url", "path", "file", "thumbnail", "value", "payload")
STDIN_SLACK_BYTES = 1024 * 1024


def parse_input(raw: str | None) -> tuple[str, dict]:
    """Split the raw input into an image source and per-request options.

    Accepts either a bare source string (URL, file path, ``file://`` URL or
    ``data:`` URL) or one compact JSON object passed as a single token.
    Tolerates the token arriving wrapped in matching quotes, which some
    shell-spawning integrations add. For JSON input, the source is taken from
    the first non-empty string among ``PAYLOAD_SOURCE_KEYS``.

    Args:
        raw: The argv token or stdin text. May be ``None``.

    Returns:
        A ``(source, options)`` tuple. ``options`` is the whole JSON object
        (source key included), or an empty dict for a bare string. The source
        is not validated here; see ``sources.resolve_source``.

    Raises:
        ImageError: ``invalid_url`` if the input is empty, is malformed JSON,
            is JSON that isn't an object, or contains no usable source.
    """
    text = (raw or "").strip()
    if not text:
        raise ImageError("invalid_url", "no payload received (expected a URL, file path, or JSON object)")
    if text[:1] in ('"', "'") and text[-1:] == text[:1]:
        text = text[1:-1].strip()

    opts: dict = {}
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ImageError(
                "invalid_url", f"payload starts with '{{' but is not valid JSON - {exc}"
            ) from None
        if not isinstance(data, dict):
            raise ImageError("invalid_url", "JSON payload must be an object")
        opts = data
        text = next(
            (data[k].strip() for k in PAYLOAD_SOURCE_KEYS
             if isinstance(data.get(k), str) and data[k].strip()),
            "",
        )

    if not text:
        raise ImageError("invalid_url", "payload contains no image source (url or path)")
    return text, opts


def read_payload(max_bytes: int) -> str | bytes | None:
    """Read the whole input from stdin when it is piped in.

    Only consulted when argv carries no source, e.g. ``echo '{...}' | alt-text``
    or ``alt-text < photo.jpg``. Input that is valid UTF-8 with no NUL bytes is
    treated as text (a URL, path or JSON payload); anything else is treated as
    raw image bytes. Every supported image format fails that text test, because
    of its first byte or the NUL bytes in its header.

    Args:
        max_bytes: The image size cap. Stdin may hold up to twice this plus
            ``STDIN_SLACK_BYTES``, room for a base64 ``data:`` URL in JSON.

    Returns:
        The stripped stdin text, the raw bytes, or ``None`` if stdin is missing,
        is an interactive terminal, or is empty.

    Raises:
        ImageError: ``too_large`` if stdin holds more than the allowance.
    """
    stream = sys.stdin
    if stream is None or stream.isatty():
        return None
    buffer = getattr(stream, "buffer", None)
    if buffer is None:                           # text-only stream (e.g. replaced in tests)
        return stream.read().strip() or None

    limit = max_bytes * 2 + STDIN_SLACK_BYTES
    data = buffer.read(limit + 1)
    if len(data) > limit:
        raise ImageError(
            "too_large", f"stdin exceeds {limit / (1024 * 1024):g}MB - raise --max-mb/ALT_MAX_MB"
        )
    if not data:
        return None
    if b"\x00" not in data:
        try:
            return data.decode("utf-8-sig").strip() or None
        except UnicodeDecodeError:
            pass
    return data


def boolean(value) -> bool:
    """Read an on/off payload value: a JSON boolean, ``0``/``1``, or a word like ``"yes"``.

    Args:
        value: The payload value.

    Returns:
        The boolean it represents.

    Raises:
        ValueError: If the value isn't a recognisable boolean.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(value)


def provider_name(value) -> str:
    """Read a provider name: a non-empty string, compared case-insensitively.

    Args:
        value: The payload or settings value.

    Returns:
        The lowercased, stripped name.

    Raises:
        ValueError: If the value isn't a non-empty string.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(value)
    return value.strip().lower()


def target_name(value) -> str:
    """Read a target: ``"web"``, ``"social"`` or ``"both"``, in any case.

    Args:
        value: The payload or settings value.

    Returns:
        The lowercased target.

    Raises:
        ValueError: If the value isn't one of ``prompts.TARGET_CHOICES``.
    """
    name = value.strip().lower() if isinstance(value, str) else None
    if name not in TARGET_CHOICES:
        raise ValueError(value)
    return name


target_name.expected = "one of " + ", ".join(TARGET_CHOICES)   # for the "must be ..." message


# key -> (argparse attribute, caster, minimum). minimum=None means no clamping.
OPTION_SPEC = {
    "provider":         ("provider",         provider_name, None),
    "target":           ("target",           target_name,   None),
    "max_chars":        ("max_chars",        int,           0),
    "max_chars_web":    ("max_chars_web",    int,           0),
    "max_chars_social": ("max_chars_social", int,           0),
    "attempts":         ("attempts",         int,           1),
    "max_edge":         ("max_edge",         int,           64),
    "num_ctx":          ("num_ctx",          int,           1024),
    "timeout":          ("timeout",          float,         5),
    "fetch_timeout":    ("fetch_timeout",    float,         1),
    "max_mb":           ("max_mb",           float,         0.1),
    "model":            ("model",            str,           None),
    "host":             ("host",             str,           None),
    "keep_alive":       ("keep_alive",       str,           None),
    "num_predict":      ("num_predict",      int,           None),
    "allow_unicode":    ("allow_unicode",    boolean,       None),
}

LOCKED_WHEN_BLOCKING = frozenset({"host", "provider"})
CHAR_LIMITS = frozenset({"max_chars", "max_chars_web", "max_chars_social"})


def limit_for(args, target: str) -> int:
    """Return the character limit for one target.

    The target's own limit (``max_chars_web`` or ``max_chars_social``) wins when
    set, including ``0`` for "no limit"; otherwise ``max_chars`` applies.

    Args:
        args: A resolved namespace.
        target: A key of ``prompts.TARGETS``.

    Returns:
        The limit in characters, or ``0`` for none.
    """
    own = getattr(args, f"max_chars_{target}", None)
    return args.max_chars if own is None else own


def apply_options(args, opts: dict, env: dict) -> None:
    """Resolve every option on ``args`` in place.

    Merge order: explicit CLI flag > payload value > environment > built-in
    default. Every argparse option defaults to ``None``, so an attribute that is
    still ``None`` means the flag was not given and a payload value may fill it.

    Values are cast to the option's type and raised to its minimum
    (``OPTION_SPEC``), whichever layer they came from. A negative
    ``num_predict`` becomes ``-1`` (unlimited); ``None`` means "derive it from
    ``max_chars``". A ``max_chars`` (or per-target ``max_chars_web`` /
    ``max_chars_social``) of ``0``, ``"0"`` or any boolean in the payload means
    "no limit"; a per-target limit left unset follows ``max_chars`` (see
    ``limit_for``). A payload can turn ``dry_run`` on but never off.
    Once the provider is known, the host, model and API key are completed
    from its defaults (see ``resolve_connection``). Afterwards,
    ``args.max_bytes`` holds the size cap in bytes.

    Args:
        args: Namespace from ``cli.parse_args``, or one built from
            ``api.Settings`` (which may also carry ``api_key``). Modified in place.
        opts: The options dict returned by ``parse_input``.
        env: Settings from ``config.load_env``.

    Raises:
        ImageError: ``invalid_url`` if a payload value can't be converted to the
            option's type; ``blocked`` if the payload tries to set an option in
            ``LOCKED_WHEN_BLOCKING`` while private URLs are blocked or an API
            key is configured; ``invalid_config`` if the provider is unknown,
            the host is malformed, or no model is set for a provider without a
            default one.
    """
    # security settings: flag or environment only, never the payload
    args.block_private_urls = bool(args.block_private_urls or env["block_private_urls"])
    args.block_local_files = bool(args.block_local_files or env["block_local_files"])

    if opts.get("dry_run") is True:
        args.dry_run = True

    from_payload = set()
    for key, (attr, caster, _) in OPTION_SPEC.items():
        if getattr(args, attr) is not None:      # explicit CLI flag -> wins outright
            continue
        if key not in opts or opts[key] is None or opts[key] == "":
            continue
        if args.block_private_urls and key in LOCKED_WHEN_BLOCKING:
            raise ImageError(
                "blocked", f"the payload may not set '{key}' while private URLs are blocked"
            )

        value = opts[key]
        if attr in CHAR_LIMITS and (isinstance(value, bool) or value in (0, "0")):
            setattr(args, attr, 0)               # explicit "no limit" for this request
            from_payload.add(key)
            continue
        try:
            converted = caster(value)
        except (TypeError, ValueError):
            expected = getattr(caster, "expected", f"a {caster.__name__}")
            raise ImageError("invalid_url", f"{key} must be {expected}, got {value!r}") from None
        setattr(args, attr, converted)
        from_payload.add(key)

    if isinstance(opts.get("context"), str) and args.context is None:
        args.context = opts["context"].strip()
    args.context = (args.context or "").strip()

    # environment / built-in default for anything still unset
    host_source = "host"
    if args.host is None and env["host"] is not None:
        host_source = ENV_VARS["host"]
    for attr, _, _ in OPTION_SPEC.values():
        if getattr(args, attr) is None:
            setattr(args, attr, env[attr])

    # minimums apply to every layer, CLI flags included
    for attr, _, minimum in OPTION_SPEC.values():
        value = getattr(args, attr)
        if minimum is not None and value is not None and value < minimum:
            setattr(args, attr, minimum)
    if args.num_predict is not None and args.num_predict < 0:
        args.num_predict = -1

    resolve_connection(args, env, host_source=host_source)
    if from_payload & LOCKED_WHEN_BLOCKING and args.api_key:
        locked = ", ".join(sorted(from_payload & LOCKED_WHEN_BLOCKING))
        raise ImageError(
            "blocked", f"the payload may not set {locked} while an API key is configured"
        )
    args.max_bytes = mb_to_bytes(args.max_mb)


def resolve_connection(args, env: dict, *, host_source: str = "host") -> None:
    """Complete the provider, host, model and API key on ``args`` in place.

    ``args.provider`` must already hold a name; it is checked and replaced by
    the provider's canonical name. Then, for each of the others, the first
    value found wins:

    * host: ``args.host`` (flag, payload or ``ALT_HOST``), the provider's own
      variable (e.g. ``OLLAMA_HOST``), the provider's default. It is then
      normalised with the provider's default port.
    * model: ``args.model`` (flag, payload or ``ALT_MODEL``), the provider's
      own variable (e.g. ``OLLAMA_MODEL``), the provider's default.
    * API key: ``args.api_key`` (Python settings only), ``ALT_API_KEY``, the
      provider's own variable (e.g. ``OPENAI_API_KEY``).

    Args:
        args: The namespace being resolved. ``args.api_key`` is created if missing.
        env: Settings from ``config.load_env``.
        host_source: Where ``args.host`` came from, for error messages.

    Raises:
        ImageError: ``invalid_config`` if the provider is unknown, the host is
            malformed, or no model is set and the provider has no default.
    """
    cls = get_provider(args.provider)
    environ = env["environ"]
    args.provider = cls.name

    host = args.host
    if host is None:
        host = env_value(environ, cls.host_env)
        host_source = cls.host_env or "host"
    if host is None:
        host = cls.default_host
    args.host = normalize_host(host, source=host_source, default_port=cls.default_port)

    args.model = args.model or env_value(environ, cls.model_env) or cls.default_model
    if not args.model:
        raise ImageError(
            "invalid_config",
            f"provider {cls.name!r} has no default model - pass --model or set {ENV_VARS['model']}",
        )

    args.api_key = (getattr(args, "api_key", None) or env["api_key"]
                    or env_value(environ, cls.api_key_env))
