"""OpenAI-compatible provider: POST {host}/chat/completions with an image part.

Works with OpenAI itself and with any server that implements the same Chat
Completions API, such as LM Studio, vLLM, llama.cpp's server, or Ollama's own
``/v1`` endpoint. Point ``host`` at the API base, the part before
``/chat/completions`` (usually ending in ``/v1``).
"""

from __future__ import annotations

import time

from ..errors import ImageError
from .base import HTTPStatusError, ModelReply, ModelRequest, Provider, post_json

# Parameters some models refuse, and what to do about it: a new name, or None to drop it.
# OpenAI's reasoning models take "max_completion_tokens" instead of "max_tokens",
# and only their default temperature.
_FALLBACKS = {"max_tokens": "max_completion_tokens", "temperature": None}


class OpenAIProvider(Provider):
    """Any OpenAI-compatible Chat Completions endpoint.

    The image is sent inline as a ``data:image/jpeg;base64`` URL in an
    ``image_url`` content part; the condense pass sends text only. If the server
    rejects ``max_tokens`` or ``temperature`` with HTTP 400 (as OpenAI's
    reasoning models do), the call is retried with ``max_completion_tokens``, or
    without ``temperature``. There is no default model: OpenAI-compatible
    servers name their models differently, so one must always be chosen.
    """

    name = "openai"
    default_host = "https://api.openai.com/v1"
    default_port = None
    default_model = None
    host_env = "OPENAI_BASE_URL"
    model_env = None
    api_key_env = "OPENAI_API_KEY"

    def generate(self, request: ModelRequest) -> ModelReply:
        """Send one non-streaming ``/chat/completions`` request.

        Args:
            request: What to send. ``num_ctx`` is ignored: the server decides
                the context window.

        Returns:
            The reply. ``done_reason`` is the server's ``finish_reason``
            (``"stop"``, ``"length"``, ...). Token counts come from ``usage``;
            ``total_duration_ms`` is the measured round trip.

        Raises:
            ImageError: ``model_error`` on an HTTP error, an unreachable server,
                a timeout, or a reply without a usable choice.
        """
        if request.image_b64:
            content = [
                {"type": "text", "text": request.prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{request.image_b64}"}},
            ]
        else:
            content = request.prompt
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "stream": False,
            "temperature": request.temperature,
        }
        if request.max_tokens > 0:
            payload["max_tokens"] = request.max_tokens

        started = time.perf_counter()
        body = self._post(payload)
        elapsed = round((time.perf_counter() - started) * 1000)

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ImageError("model_error", f"{self.host} returned no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        usage = body.get("usage") or {}
        return ModelReply(
            text=_message_text(message),
            done_reason=choice.get("finish_reason"),
            eval_count=usage.get("completion_tokens"),
            prompt_eval_count=usage.get("prompt_tokens"),
            total_duration_ms=elapsed,
        )

    def _post(self, payload: dict) -> dict:
        """POST to ``{host}/chat/completions``, adapting to parameters the model refuses.

        Args:
            payload: The request body. Modified in place when a parameter is
                renamed or dropped.

        Returns:
            The parsed JSON response body.

        Raises:
            ImageError: ``model_error`` on a failure that no fallback fixes.
        """
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        for _ in range(len(_FALLBACKS) + 1):
            try:
                return post_json(f"{self.host}/chat/completions", payload, timeout=self.timeout,
                                 service="the model server", headers=headers)
            except HTTPStatusError as exc:
                param = _refused_param(exc, payload)
                if param is None:
                    raise _model_error(exc, self.api_key) from None
                value = payload.pop(param)
                if _FALLBACKS[param]:
                    payload[_FALLBACKS[param]] = value
        raise ImageError("model_error", "the model server kept refusing the request's parameters")


def _refused_param(exc: HTTPStatusError, payload: dict) -> str | None:
    """Return the payload parameter a 400 error complains about, if one can be adapted."""
    if exc.status != 400:
        return None
    detail = exc.detail.lower()
    return next((p for p in _FALLBACKS if p in payload and p in detail), None)


def _model_error(exc: HTTPStatusError, api_key: str | None) -> ImageError:
    """Turn an HTTP error into a ``model_error``, with a hint for authentication failures."""
    if exc.status in (401, 403):
        hint = "check the API key" if api_key else "no API key is set (ALT_API_KEY or OPENAI_API_KEY)"
        return ImageError("model_error", f"model server refused the request (HTTP {exc.status}) - {hint}")
    return ImageError("model_error", f"model server HTTP {exc.status} - {exc.detail}")


def _message_text(message: dict) -> str:
    """Get the text of a chat message.

    ``content`` may be a string or a list of parts. If it is empty, a
    ``reasoning_content`` or ``reasoning`` field (used by some servers for
    reasoning models) is used instead, like Ollama's ``thinking`` fallback.

    Args:
        message: ``choices[0].message`` from the reply.

    Returns:
        The stripped text, or ``""``.
    """
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text") or "" for part in content
                          if isinstance(part, dict) and part.get("type") in ("text", "output_text"))
    text = str(content or "").strip()
    if not text:
        text = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    return text
