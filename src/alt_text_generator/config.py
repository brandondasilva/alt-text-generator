"""Built-in defaults and environment-variable settings.

Precedence for every option:
    explicit CLI flag  >  JSON payload value  >  environment variable  >  default

Environment (all optional):
    ALT_PROVIDER            ollama (or openai, or a provider added by a plugin)
    ALT_HOST                the provider's base URL; for ollama, a bare "host:port" or
                            Ollama's own bind form such as "0.0.0.0:11434" also works
    ALT_MODEL               the model name
    ALT_API_KEY             API key sent as a bearer token (never from a payload)
    OLLAMA_KEEP_ALIVE       30m   (ollama only)
    ALT_NUM_CTX             8192
    ALT_NUM_PREDICT         unset (no limit, or a cap derived from ALT_MAX_CHARS)
    ALT_TARGET              web   (web, social, or both for one description of each)
    ALT_MAX_CHARS           0     (0 = no limit)
    ALT_MAX_CHARS_WEB       unset (the web description's own limit; overrides ALT_MAX_CHARS)
    ALT_MAX_CHARS_SOCIAL    unset (the social description's own limit; overrides ALT_MAX_CHARS)
    ALT_ATTEMPTS            3     (1 generate + up to 2 condense passes)
    ALT_TIMEOUT             300   (seconds, per model call)
    ALT_FETCH_TIMEOUT       60    (seconds, for downloading an image URL)
    ALT_MAX_MB              25    (size cap for any image source)
    ALT_MAX_EDGE            1024  (longest edge in px; never upscales)
    ALT_ALLOWED_EXT         jpg,jpeg,png,webp,gif,bmp,tif,tiff, plus heic,heif and
                            avif when a decoder for them is installed
    ALT_BLOCK_PRIVATE_URLS  0     (1 = refuse image URLs on private/internal networks)
    ALT_BLOCK_LOCAL_FILES   0     (1 = refuse local file paths and file:// URLs)
    ALT_EXIT_ZERO           0     (1 = exit with status 0 even when the request fails)
    ALT_ALLOW_UNICODE       0     (1 = keep accents, other scripts and typographic
                                  punctuation; by default alt text is plain ASCII)

Each provider also reads its own variables, after the ALT_* ones:
    ollama   OLLAMA_HOST (default http://localhost:11434), OLLAMA_MODEL (default qwen3.5:4b)
    openai   OPENAI_BASE_URL (default https://api.openai.com/v1), OPENAI_API_KEY;
             there is no default model, so ALT_MODEL or --model is required

Booleans accept 1/0, true/false, yes/no and on/off, in any case.

Settings are read when a request runs, not when this module is imported, so a
malformed value is reported as an ``invalid_config`` error in the JSON result
instead of crashing the program.

Attributes:
    DEFAULTS: Built-in value of every setting. ``allowed_ext`` is ``None`` here,
        meaning "the base formats plus whatever optional decoders are installed";
        ``host``, ``model`` and ``api_key`` are ``None``, meaning "ask the provider".
    ENV_VARS: Setting name -> environment variable that overrides it.
    BASE_ALLOWED_EXT: Formats Pillow can always decode.
    OLLAMA_DEFAULT_PORT: Port ``normalize_host`` adds by default to a host given
        without scheme or port, matching how Ollama itself reads ``OLLAMA_HOST``.
"""

from __future__ import annotations

import os
import urllib.parse
from collections.abc import Mapping

from .errors import ImageError
from .imaging import optional_decoder_exts
from .prompts import DEFAULT_TARGET, TARGET_CHOICES

DEFAULTS = {
    "provider": "ollama",
    "host": None,
    "model": None,
    "api_key": None,
    "keep_alive": "30m",
    "num_ctx": 8192,
    "num_predict": None,
    "target": DEFAULT_TARGET,
    "max_chars": 0,
    "max_chars_web": None,
    "max_chars_social": None,
    "attempts": 3,
    "timeout": 300.0,
    "fetch_timeout": 60.0,
    "max_mb": 25.0,
    "max_edge": 1024,
    "allowed_ext": None,
    "block_private_urls": False,
    "block_local_files": False,
    "exit_zero": False,
    "allow_unicode": False,
}

ENV_VARS = {
    "provider": "ALT_PROVIDER",
    "host": "ALT_HOST",
    "model": "ALT_MODEL",
    "api_key": "ALT_API_KEY",
    "keep_alive": "OLLAMA_KEEP_ALIVE",
    "num_ctx": "ALT_NUM_CTX",
    "num_predict": "ALT_NUM_PREDICT",
    "target": "ALT_TARGET",
    "max_chars": "ALT_MAX_CHARS",
    "max_chars_web": "ALT_MAX_CHARS_WEB",
    "max_chars_social": "ALT_MAX_CHARS_SOCIAL",
    "attempts": "ALT_ATTEMPTS",
    "timeout": "ALT_TIMEOUT",
    "fetch_timeout": "ALT_FETCH_TIMEOUT",
    "max_mb": "ALT_MAX_MB",
    "max_edge": "ALT_MAX_EDGE",
    "allowed_ext": "ALT_ALLOWED_EXT",
    "block_private_urls": "ALT_BLOCK_PRIVATE_URLS",
    "block_local_files": "ALT_BLOCK_LOCAL_FILES",
    "exit_zero": "ALT_EXIT_ZERO",
    "allow_unicode": "ALT_ALLOW_UNICODE",
}

BASE_ALLOWED_EXT = frozenset({"jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"})

OLLAMA_DEFAULT_PORT = 11434

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_UNSPECIFIED_HOSTS = {"0.0.0.0", "::"}


def load_env(environ: Mapping[str, str] | None = None) -> dict:
    """Read every setting from the environment, falling back to ``DEFAULTS``.

    Unset and empty variables both mean "use the default". Numbers are parsed
    and raised to a sensible minimum, and ``max_bytes`` is derived from
    ``max_mb``. ``ALT_HOST`` is checked here but kept as written: it is
    normalised once the provider, and so its default port, is known. The
    provider's own variables (``OLLAMA_HOST``, ``OPENAI_API_KEY``, ...) are
    read later, from the ``environ`` entry, for the same reason.

    Args:
        environ: Mapping to read from. Defaults to ``os.environ``.

    Returns:
        A dict with every key in ``DEFAULTS`` (``allowed_ext`` resolved to a
        set of lowercase extensions without dots), plus ``max_bytes`` and
        ``environ``, the mapping that was read.

    Raises:
        ImageError: ``invalid_config`` naming the variable, if a value can't be
            parsed.
    """
    environ = os.environ if environ is None else environ

    def raw(key):
        return env_value(environ, ENV_VARS[key])

    def number(key, caster, minimum):
        value = raw(key)
        if value is None:
            return DEFAULTS[key]
        try:
            return max(minimum, caster(value))
        except ValueError:
            raise ImageError(
                "invalid_config", f"{ENV_VARS[key]} must be a number, got {value!r}"
            ) from None

    num_predict = raw("num_predict")
    try:
        num_predict = None if num_predict is None else max(-1, int(num_predict))
    except ValueError:
        raise ImageError(
            "invalid_config", f"ALT_NUM_PREDICT must be a whole number, got {num_predict!r}"
        ) from None

    host = raw("host")
    if host is not None:
        normalize_host(host, source=ENV_VARS["host"])          # report a bad value early

    target = (raw("target") or DEFAULTS["target"]).lower()
    if target not in TARGET_CHOICES:
        raise ImageError(
            "invalid_config", f"ALT_TARGET must be one of {', '.join(TARGET_CHOICES)}, got {target!r}"
        )

    settings = {
        "provider": (raw("provider") or DEFAULTS["provider"]).lower(),
        "target": target,
        "host": host,
        "model": raw("model"),
        "api_key": raw("api_key"),
        "keep_alive": raw("keep_alive") or DEFAULTS["keep_alive"],
        "num_ctx": number("num_ctx", int, 1024),
        "num_predict": num_predict,
        "max_chars": number("max_chars", int, 0),
        "max_chars_web": number("max_chars_web", int, 0),
        "max_chars_social": number("max_chars_social", int, 0),
        "attempts": number("attempts", int, 1),
        "timeout": number("timeout", float, 5.0),
        "fetch_timeout": number("fetch_timeout", float, 1.0),
        "max_mb": number("max_mb", float, 0.1),
        "max_edge": number("max_edge", int, 64),
        "allowed_ext": parse_ext_list(raw("allowed_ext")),
        "block_private_urls": parse_bool(raw("block_private_urls"), "block_private_urls"),
        "block_local_files": parse_bool(raw("block_local_files"), "block_local_files"),
        "exit_zero": parse_bool(raw("exit_zero"), "exit_zero"),
        "allow_unicode": parse_bool(raw("allow_unicode"), "allow_unicode"),
    }
    settings["max_bytes"] = mb_to_bytes(settings["max_mb"])
    settings["environ"] = environ
    return settings


def env_value(environ: Mapping[str, str], name: str | None) -> str | None:
    """Read one environment variable, treating unset, empty and blank alike.

    Args:
        environ: The mapping to read from.
        name: The variable name, or ``None``.

    Returns:
        The stripped value, or ``None``.
    """
    value = environ.get(name) if name else None
    return None if value is None or value.strip() == "" else value.strip()


def mb_to_bytes(max_mb: float) -> int:
    """Convert a size cap in megabytes (MiB) to bytes."""
    return int(max_mb * 1024 * 1024)


def default_allowed_ext() -> set[str]:
    """Return the formats accepted when ``ALT_ALLOWED_EXT`` isn't set.

    Returns:
        ``BASE_ALLOWED_EXT`` plus any formats an installed optional decoder adds
        (HEIC/HEIF with ``pillow-heif``, AVIF with an AVIF-enabled Pillow).
    """
    return set(BASE_ALLOWED_EXT) | optional_decoder_exts()


def parse_ext_list(value: str | None) -> set[str]:
    """Parse a comma-separated extension list such as ``"jpg, .PNG,webp"``.

    Args:
        value: The list, or ``None`` for the default.

    Returns:
        Lowercase extensions without dots, or ``default_allowed_ext()`` if
        ``value`` is ``None``.
    """
    if value is None:
        return default_allowed_ext()
    return {e.strip().lower().lstrip(".") for e in value.split(",") if e.strip()}


def parse_bool(value: str | None, key: str) -> bool:
    """Parse an on/off environment value.

    Args:
        value: The raw value, or ``None`` for the default.
        key: Setting name, used for the default and in the error message.

    Returns:
        The parsed boolean, or ``DEFAULTS[key]`` if ``value`` is ``None``.

    Raises:
        ImageError: ``invalid_config`` if the value isn't a recognised boolean.
    """
    if value is None:
        return DEFAULTS[key]
    lowered = value.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ImageError(
        "invalid_config", f"{ENV_VARS[key]} must be 1/0, true/false, yes/no or on/off, got {value!r}"
    )


def normalize_host(value: str, *, source: str = "host",
                   default_port: int | None = OLLAMA_DEFAULT_PORT) -> str:
    """Turn any reasonable way of writing the model server's address into a base URL.

    * A trailing slash is removed.
    * With no scheme, ``http://`` is added, plus ``default_port`` if no port is
      given. For Ollama (port 11434) this matches how Ollama reads its own
      ``OLLAMA_HOST``, so a value set for the server (e.g. ``0.0.0.0:11434``)
      also works here.
    * Credentials (``user:pass@``) and a path prefix are kept.
    * The "listen on all interfaces" addresses ``0.0.0.0`` and ``::`` aren't
      valid places to connect to on every platform, so they become ``localhost``.

    Args:
        value: The host as configured, e.g. ``"localhost:11434"`` or
            ``"https://ollama.example.com"``.
        source: Where the value came from, for the error message.
        default_port: Port added when the value has neither scheme nor port, or
            ``None`` to add none.

    Returns:
        A base URL such as ``http://localhost:11434``, without a trailing slash.

    Raises:
        ImageError: ``invalid_config`` if the value is empty, uses a scheme other
            than http/https, or has an invalid port.
    """
    host = str(value).strip()
    if not host:
        raise ImageError("invalid_config", f"{source} is empty")
    had_scheme = "://" in host
    host = host.rstrip("/")
    if not had_scheme:
        host = "http://" + host

    parsed = urllib.parse.urlsplit(host)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ImageError("invalid_config", f"{source} must be an http(s) address, got {value!r}")
    try:
        port = parsed.port
    except ValueError:
        raise ImageError("invalid_config", f"{source} has an invalid port: {value!r}") from None

    hostname = parsed.hostname
    if hostname in _UNSPECIFIED_HOSTS:
        hostname = "localhost"
    if port is None and not had_scheme:
        port = default_port

    userinfo = parsed.netloc.rpartition("@")[0]
    netloc = f"[{hostname}]" if ":" in hostname else hostname
    if userinfo:
        netloc = f"{userinfo}@{netloc}"
    if port is not None:
        netloc += f":{port}"
    return urllib.parse.urlunsplit((parsed.scheme.lower(), netloc, parsed.path, "", "")).rstrip("/")
