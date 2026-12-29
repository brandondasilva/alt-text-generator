"""The provider interface every model adapter implements, plus a shared HTTP helper.

A provider turns one ``ModelRequest`` (a prompt, an optional JPEG, and limits)
into one ``ModelReply``. Everything else, such as loading and resizing the
image, building prompts, condensing over-long text and cleaning the output,
happens in the pipeline and is the same for every provider.

To add a provider, subclass ``Provider``, set its class attributes and
implement ``generate``, then register it with ``providers.register_provider``
or through the ``alt_text_generator.providers`` entry-point group.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import ClassVar

from ..errors import ImageError


@dataclass(frozen=True)
class ModelRequest:
    """One call to a model, in provider-neutral terms.

    Attributes:
        prompt: The full prompt text.
        image_b64: The prepared image as a base64-encoded JPEG, or ``None`` for a
            text-only call (the condense pass).
        max_tokens: Most tokens to generate; ``-1`` means no limit.
        temperature: Sampling temperature.
        num_ctx: Context window size in tokens. Providers that can't set it
            ignore it.
    """

    prompt: str
    image_b64: str | None
    max_tokens: int
    temperature: float
    num_ctx: int


@dataclass(frozen=True)
class ModelReply:
    """What a provider returns for one ``ModelRequest``.

    Attributes:
        text: The raw generated text, before cleanup. May be empty.
        done_reason: ``"stop"`` if the model finished, ``"length"`` if it hit a
            token or context limit, or the provider's own value otherwise.
        eval_count: Tokens generated, if reported.
        prompt_eval_count: Prompt tokens processed (image included), if reported.
        total_duration_ms: Time the call took, in milliseconds.
        load_duration_ms: Time spent loading the model, if reported.
    """

    text: str
    done_reason: str | None
    eval_count: int | None = None
    prompt_eval_count: int | None = None
    total_duration_ms: int | None = None
    load_duration_ms: int | None = None


class Provider:
    """Base class for model adapters.

    Subclasses set the class attributes below and implement ``generate``.

    Attributes:
        name: The name used to select the provider (``--provider``,
            ``ALT_PROVIDER``, ``Settings.provider``).
        default_host: Base URL used when no host is configured.
        default_port: Port added to a host written without scheme or port, or
            ``None`` to add none.
        default_model: Model used when none is configured, or ``None`` if the
            user must always choose one.
        host_env: The provider's own environment variable for the host, read
            after ``ALT_HOST``, or ``None``.
        model_env: The provider's own environment variable for the model, read
            after ``ALT_MODEL``, or ``None``.
        api_key_env: The provider's own environment variable for the API key,
            read after ``ALT_API_KEY``, or ``None``.
        host: The normalised base URL this instance talks to.
        model: The model this instance asks for.
        api_key: The API key, or ``None``.
        timeout: Socket timeout in seconds for each call.
        keep_alive: Ollama's keep-alive setting; other providers ignore it.
    """

    name: ClassVar[str] = ""
    default_host: ClassVar[str] = ""
    default_port: ClassVar[int | None] = None
    default_model: ClassVar[str | None] = None
    host_env: ClassVar[str | None] = None
    model_env: ClassVar[str | None] = None
    api_key_env: ClassVar[str | None] = None

    def __init__(self, *, host: str, model: str, api_key: str | None = None,
                 timeout: float = 300.0, keep_alive: str | None = None):
        """Store the connection settings.

        Args:
            host: Normalised base URL, without a trailing slash.
            model: Model name.
            api_key: API key, or ``None``.
            timeout: Socket timeout in seconds for each call.
            keep_alive: Ollama's keep-alive setting; other providers ignore it.
        """
        self.host = host
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.keep_alive = keep_alive

    def __repr__(self) -> str:
        """Show the provider, host and model, never the API key."""
        return f"<{type(self).__name__} host={self.host!r} model={self.model!r}>"

    def generate(self, request: ModelRequest) -> ModelReply:
        """Run one model call.

        Args:
            request: What to send.

        Returns:
            The model's reply.

        Raises:
            ImageError: ``model_error`` if the call fails.
        """
        raise NotImplementedError


class HTTPStatusError(Exception):
    """A model server answered with an HTTP error status.

    Raised by ``post_json`` so an adapter can inspect the status and body (to
    retry without an unsupported option, say) before reporting a failure.

    Attributes:
        status: The HTTP status code.
        detail: The start of the response body.
    """

    def __init__(self, status: int, detail: str):
        """Create the error.

        Args:
            status: The HTTP status code.
            detail: The start of the response body.
        """
        super().__init__(f"HTTP {status} - {detail}")
        self.status = status
        self.detail = detail


def post_json(url: str, payload: dict, *, timeout: float, service: str,
              headers: dict[str, str] | None = None) -> dict:
    """POST a JSON body and return the decoded JSON reply.

    Args:
        url: The full endpoint URL.
        payload: The request body.
        timeout: Socket timeout in seconds.
        service: Name used in error messages, e.g. ``"Ollama"``.
        headers: Extra request headers, such as ``Authorization``.

    Returns:
        The parsed JSON response body.

    Raises:
        HTTPStatusError: On an HTTP error status.
        ImageError: ``model_error`` if the server can't be reached, the call
            times out, or the reply isn't a JSON object.
    """
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPStatusError(exc.code, exc.read().decode("utf-8", "replace")[:400]) from None
    except urllib.error.URLError as exc:
        raise ImageError("model_error", f"cannot reach {service} at {url} - {exc.reason}") from None
    except TimeoutError:
        raise ImageError("model_error", f"model call exceeded {timeout:.0f}s") from None
    except ValueError:
        raise ImageError("model_error", f"{service} at {url} returned a reply that isn't JSON") from None
    if not isinstance(body, dict):
        raise ImageError("model_error", f"{service} at {url} returned a reply that isn't a JSON object")
    return body
