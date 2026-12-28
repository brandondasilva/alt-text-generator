"""Ollama provider: POST /api/generate with an optional base64 image."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from ..errors import ImageError


def call_ollama(prompt: str, *, image_b64: str | None, model: str, host: str,
                keep_alive: str, timeout: float, num_ctx: int,
                num_predict: int, temperature: float = 0.2) -> tuple[str, dict]:
    """Send one non-streaming request to Ollama's ``/api/generate`` endpoint.

    Reasoning output is switched off (``think: false``). Ollama builds or
    models that reject that option with HTTP 400 are retried once without it.
    If the reply's ``response`` field is empty, its ``thinking`` field is used
    instead.

    Args:
        prompt: The full prompt text.
        image_b64: Base64-encoded JPEG to attach, or ``None`` for a text-only call.
        model: Ollama model name, e.g. ``"qwen3.5:4b"``.
        host: Ollama base URL without a trailing slash.
        keep_alive: How long Ollama keeps the model loaded afterwards, e.g. ``"30m"``.
        timeout: Socket timeout in seconds (connecting, and waiting for the reply).
        num_ctx: Context window size in tokens.
        num_predict: Maximum tokens to generate; ``-1`` means no limit.
        temperature: Sampling temperature.

    Returns:
        ``(raw_text, metrics)``. ``metrics`` holds ``done_reason`` (``"stop"``
        when the model finished, ``"length"`` when it hit a limit),
        ``hit_token_cap``, ``eval_count``, ``prompt_eval_count``,
        ``total_duration_ms``, ``load_duration_ms`` and ``num_ctx``.

    Raises:
        ImageError: ``model_error`` on an HTTP error, an unreachable server, or
            a timeout.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,             # suppress reasoning output (dropped on a 400, see below)
        "keep_alive": keep_alive,   # keeps the model warm between calls
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": num_predict,   # -1 = unlimited; stop on the model's end token
            "num_ctx": num_ctx,
            "repeat_penalty": 1.05,
        },
    }
    if image_b64:
        payload["images"] = [image_b64]

    try:
        body = _post_generate(host, payload, timeout)
    except _ThinkUnsupported:
        payload.pop("think")
        body = _post_generate(host, payload, timeout)

    raw = (body.get("response") or "").strip() or str(body.get("thinking") or "").strip()
    metrics = {
        "done_reason": body.get("done_reason"),                  # "stop" = finished naturally
        "hit_token_cap": body.get("done_reason") == "length",
        "eval_count": body.get("eval_count"),
        "prompt_eval_count": body.get("prompt_eval_count"),
        "total_duration_ms": round((body.get("total_duration") or 0) / 1e6) or None,
        "load_duration_ms": round((body.get("load_duration") or 0) / 1e6) or None,
        "num_ctx": num_ctx,
    }
    return raw, metrics


class _ThinkUnsupported(Exception):
    """Ollama answered HTTP 400 because it doesn't accept the ``think`` option."""


def _post_generate(host: str, payload: dict, timeout: float) -> dict:
    """POST ``payload`` to ``{host}/api/generate`` and return the decoded JSON reply.

    Args:
        host: Ollama base URL without a trailing slash.
        payload: The request body.
        timeout: Socket timeout in seconds.

    Returns:
        The parsed JSON response body.

    Raises:
        _ThinkUnsupported: On HTTP 400 mentioning "think" when the payload sets it.
        ImageError: ``model_error`` on any other HTTP error, an unreachable
            server, a timeout, or a reply that isn't JSON.
    """
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        if exc.code == 400 and "think" in payload and "think" in detail.lower():
            raise _ThinkUnsupported() from None
        raise ImageError("model_error", f"Ollama HTTP {exc.code} — {detail}") from None
    except urllib.error.URLError as exc:
        raise ImageError("model_error", f"cannot reach Ollama at {host} — {exc.reason}") from None
    except TimeoutError:
        raise ImageError("model_error", f"model call exceeded {timeout:.0f}s") from None
    except ValueError:
        raise ImageError("model_error", f"Ollama at {host} returned a reply that isn't JSON") from None
