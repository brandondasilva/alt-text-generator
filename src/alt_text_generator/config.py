"""Environment-derived defaults.

Precedence for every option:
    explicit CLI flag  >  JSON payload value  >  environment variable  >  default

Environment (all optional):
    OLLAMA_HOST       http://localhost:11434
    OLLAMA_MODEL      qwen3.5:4b
    OLLAMA_KEEP_ALIVE 30m
    ALT_NUM_CTX       8192
    ALT_NUM_PREDICT   -1    (-1 = generate until the model's own stop token)
    ALT_MAX_CHARS     0     (0 = no limit)
    ALT_ATTEMPTS      3     (1 generate + up to 2 condense passes)
    ALT_TIMEOUT       300   (seconds, per model call)
    ALT_MAX_MB        25    (size cap for any image source)
    ALT_MAX_EDGE      1028  (longest edge in px; never upscales)
    ALT_ALLOWED_EXT   jpg,jpeg,png,webp,gif,bmp,tif,tiff

Attributes:
    ENV: The resolved defaults, read once when this module is first imported.
        Keys: ``host``, ``model``, ``keep_alive``, ``num_ctx``, ``num_predict``,
        ``max_chars``, ``attempts``, ``timeout``, ``max_edge``, ``max_bytes``
        and ``allowed_ext`` (a set of lowercase extensions without dots).
"""

from __future__ import annotations

import os


def _env(name: str, default):
    """Read an environment variable, treating unset and empty the same.

    Args:
        name: Environment variable name.
        default: Value returned when the variable is unset or an empty string.

    Returns:
        The variable's string value, or ``default`` unchanged (any type).
    """
    value = os.environ.get(name)
    return default if value is None or value == "" else value


ENV = {
    "host": _env("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
    "model": _env("OLLAMA_MODEL", "qwen3.5:4b"),
    "keep_alive": _env("OLLAMA_KEEP_ALIVE", "30m"),
    "num_ctx": int(_env("ALT_NUM_CTX", 8192)),
    "num_predict": int(_env("ALT_NUM_PREDICT", -1)),
    "max_chars": int(_env("ALT_MAX_CHARS", 0)),
    "attempts": max(1, int(_env("ALT_ATTEMPTS", 3))),
    "timeout": float(_env("ALT_TIMEOUT", 300)),
    "max_edge": int(_env("ALT_MAX_EDGE", 1028)),
    "max_bytes": int(float(_env("ALT_MAX_MB", 25)) * 1024 * 1024),
    "allowed_ext": {
        e.strip().lower().lstrip(".")
        for e in _env("ALT_ALLOWED_EXT", "jpg,jpeg,png,webp,gif,bmp,tif,tiff").split(",")
        if e.strip()
    },
}
