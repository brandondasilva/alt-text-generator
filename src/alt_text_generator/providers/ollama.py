"""Ollama provider: POST /api/generate with an optional base64 image."""

from __future__ import annotations

from ..errors import ImageError
from .base import HTTPStatusError, ModelReply, ModelRequest, Provider, post_json


class OllamaProvider(Provider):
    """A local or remote Ollama server, through its native ``/api/generate`` endpoint.

    Reasoning output is switched off (``think: false``). Ollama builds or models
    that reject that option with HTTP 400 are retried once without it. If the
    reply's ``response`` field is empty, its ``thinking`` field is used instead.
    An API key, if set, is sent as a bearer token, for servers behind an
    authenticating proxy.
    """

    name = "ollama"
    default_host = "http://localhost:11434"
    default_port = 11434
    default_model = "qwen3.5:4b"
    host_env = "OLLAMA_HOST"
    model_env = "OLLAMA_MODEL"
    api_key_env = None

    def generate(self, request: ModelRequest) -> ModelReply:
        """Send one non-streaming ``/api/generate`` request.

        Args:
            request: What to send. ``num_ctx`` sets Ollama's context window.

        Returns:
            The reply. ``done_reason`` is Ollama's own (``"stop"`` or ``"length"``).

        Raises:
            ImageError: ``model_error`` on an HTTP error, an unreachable server,
                a timeout, or a reply that isn't JSON.
        """
        payload = {
            "model": self.model,
            "prompt": request.prompt,
            "stream": False,
            "think": False,                  # suppress reasoning output (dropped on a 400, see below)
            "keep_alive": self.keep_alive,   # keeps the model warm between calls
            "options": {
                "temperature": request.temperature,
                "top_p": 0.9,
                "num_predict": request.max_tokens,   # -1 = unlimited; stop on the model's end token
                "num_ctx": request.num_ctx,
                "repeat_penalty": 1.05,
            },
        }
        if request.image_b64:
            payload["images"] = [request.image_b64]

        try:
            body = self._post(payload)
        except _ThinkUnsupported:
            payload.pop("think")
            body = self._post(payload)

        raw = (body.get("response") or "").strip() or str(body.get("thinking") or "").strip()
        return ModelReply(
            text=raw,
            done_reason=body.get("done_reason"),
            eval_count=body.get("eval_count"),
            prompt_eval_count=body.get("prompt_eval_count"),
            total_duration_ms=round((body.get("total_duration") or 0) / 1e6) or None,
            load_duration_ms=round((body.get("load_duration") or 0) / 1e6) or None,
        )

    def _post(self, payload: dict) -> dict:
        """POST ``payload`` to ``{host}/api/generate`` and return the decoded reply.

        Args:
            payload: The request body.

        Returns:
            The parsed JSON response body.

        Raises:
            _ThinkUnsupported: On HTTP 400 mentioning "think" when the payload sets it.
            ImageError: ``model_error`` on any other failure.
        """
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        try:
            return post_json(f"{self.host}/api/generate", payload, timeout=self.timeout,
                             service="Ollama", headers=headers)
        except HTTPStatusError as exc:
            if exc.status == 400 and "think" in payload and "think" in exc.detail.lower():
                raise _ThinkUnsupported() from None
            raise ImageError("model_error", f"Ollama HTTP {exc.status} - {exc.detail}") from None


class _ThinkUnsupported(Exception):
    """Ollama answered HTTP 400 because it doesn't accept the ``think`` option."""
