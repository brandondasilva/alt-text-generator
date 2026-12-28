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
    ALT_MAX_MB        25    (download size cap)
    ALT_MAX_EDGE      1028  (longest edge in px; never upscales)
    ALT_ALLOWED_EXT   jpg,jpeg,png,webp,gif,bmp,tif,tiff
"""

from __future__ import annotations

import os


def _env(name: str, default):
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
