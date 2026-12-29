"""The Python API: ``generate_alt_text`` and its ``Settings``.

Example::

    from alt_text_generator import Settings, generate_alt_text

    result = generate_alt_text("photo.jpg", max_chars=125)
    if result["success"]:
        print(result["alt_text"])

    cloud = Settings(provider="openai", model="your-vision-model", max_chars=125)
    result = generate_alt_text("https://example.com/photo.jpg", cloud)

The result is the same dict the command line prints as JSON. Settings given in
code outrank environment variables, as CLI flags do; pass ``environ={}`` to
ignore the environment entirely.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, TypedDict

from .errors import ImageError
from .options import OPTION_SPEC
from .pipeline import run_source


@dataclasses.dataclass(frozen=True)
class Settings:
    """Options for ``generate_alt_text``. ``None`` means "environment, then default".

    Each field matches the CLI flag of the same name (see ``alt-text --help``).

    Attributes:
        provider: ``"ollama"`` (default), ``"openai"``, or a registered plugin.
        model: Model name. Required for providers without a default model.
        host: The provider's base URL.
        api_key: API key, sent as a bearer token. Hidden from ``repr``.
        target: ``"web"`` (default), ``"social"``, or ``"both"`` for one of each.
        max_chars: Character budget; ``0`` means no limit.
        max_chars_web: The web description's own budget, overriding ``max_chars``.
        max_chars_social: The social description's own budget, overriding ``max_chars``.
        context: A hint about the image, e.g. ``"concert photography"``.
        allow_unicode: Keep accents, other scripts and typographic punctuation
            instead of converting to plain ASCII.
        attempts: Most model calls when fitting ``max_chars``.
        keep_alive: How long Ollama keeps the model loaded.
        num_ctx: Context window in tokens (Ollama).
        num_predict: Token cap; ``-1`` means none.
        timeout: Seconds per model call.
        fetch_timeout: Seconds for downloading an image URL.
        max_mb: Size cap for the image, in megabytes.
        max_edge: Longest edge in pixels sent to the model.
        block_private_urls: Refuse image URLs on private or internal networks.
        block_local_files: Refuse local paths and ``file://`` URLs.
        dry_run: Load and resize the image but skip the model.
    """

    provider: str | None = None
    model: str | None = None
    host: str | None = None
    api_key: str | None = dataclasses.field(default=None, repr=False)
    target: str | None = None
    max_chars: int | None = None
    max_chars_web: int | None = None
    max_chars_social: int | None = None
    context: str | None = None
    allow_unicode: bool | None = None
    attempts: int | None = None
    keep_alive: str | None = None
    num_ctx: int | None = None
    num_predict: int | None = None
    timeout: float | None = None
    fetch_timeout: float | None = None
    max_mb: float | None = None
    max_edge: int | None = None
    block_private_urls: bool = False
    block_local_files: bool = False
    dry_run: bool = False

    def replace(self, **changes: Any) -> Settings:
        """Return a copy with some fields changed.

        Args:
            **changes: Field names and their new values.

        Returns:
            The new ``Settings``.

        Raises:
            TypeError: If a name isn't a field.
        """
        return dataclasses.replace(self, **changes)


class AltTextResult(TypedDict):
    """The result of one request: the dict the CLI prints as JSON.

    See ``pipeline._run`` for what each field holds.
    """

    success: bool
    alt_text: str
    char_count: int
    max_chars: int | None
    over_limit: bool
    complete: bool
    warning: str | None
    error: str | None
    error_code: str | None
    source_url: str | None
    source_type: str | None
    model: str | None
    version: str
    variants: dict
    image: dict
    metrics: dict
    attempts: list
    effective_options: dict
    timings_ms: dict


def generate_alt_text(
    source: str | bytes | os.PathLike,
    settings: Settings | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    raise_on_error: bool = False,
    **overrides: Any,
) -> AltTextResult:
    """Describe one image.

    Args:
        source: An http(s) URL, a local path (``str`` or ``pathlib.Path``), a
            ``file://`` URL, a ``data:`` URL, or the image file's bytes.
        settings: Options; omitted fields fall back to the environment and then
            the built-in defaults.
        environ: Environment to read settings from. Defaults to ``os.environ``;
            pass ``{}`` to ignore it.
        raise_on_error: Raise ``ImageError`` instead of returning a failed
            result. The exception's ``result`` attribute holds the result.
        **overrides: Shortcuts for ``Settings`` fields, applied on top of
            ``settings``, e.g. ``generate_alt_text("a.jpg", max_chars=125)``.

    Returns:
        The result. Check ``result["success"]``; on failure ``error_code`` and
        ``error`` say why.

    Raises:
        TypeError: If ``source`` isn't one of the accepted types, or an override
            isn't a ``Settings`` field. These are mistakes in the calling code,
            so they are raised even without ``raise_on_error``.
        ImageError: Only with ``raise_on_error``, when the request fails.
    """
    settings = settings or Settings()
    if overrides:
        settings = settings.replace(**overrides)
    raw = _source_value(source)
    args = _namespace(settings)

    result = run_source(raw, args, environ=environ, before=lambda: _check_types(args))
    if raise_on_error and not result["success"]:
        raise ImageError(result["error_code"], result["error"], result=result)
    return result


def _source_value(source) -> str | bytes:
    """Turn an accepted ``source`` into the string or bytes the pipeline takes.

    Raises:
        TypeError: If ``source`` isn't a ``str``, path-like object or bytes-like object.
    """
    if isinstance(source, os.PathLike):
        source = os.fspath(source)
        return os.fsdecode(source) if isinstance(source, bytes) else source
    if isinstance(source, str):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    raise TypeError(f"source must be a str, path or bytes, not {type(source).__name__}")


def _namespace(settings: Settings) -> SimpleNamespace:
    """Build the namespace the pipeline expects, with settings in place of CLI flags."""
    values = dataclasses.asdict(settings)
    return SimpleNamespace(url=None, url_flag=None, exit_zero=False, **values)


def _check_types(args: SimpleNamespace) -> None:
    """Convert each setting to its type, the way payload values are converted.

    Raises:
        ImageError: ``invalid_config`` naming the setting if a value can't be
            converted.
    """
    for key, (attr, caster, _) in OPTION_SPEC.items():
        value = getattr(args, attr)
        if value is None:
            continue
        if caster in (int, float) and isinstance(value, bool):
            raise ImageError("invalid_config", f"settings.{key} must be a number, got {value!r}")
        try:
            setattr(args, attr, caster(value))
        except (TypeError, ValueError):
            raise ImageError("invalid_config", f"settings.{key} has an invalid value: {value!r}") from None
    for key in ("context", "api_key"):
        value = getattr(args, key)
        if value is not None and not isinstance(value, str):
            raise ImageError("invalid_config", f"settings.{key} must be a string, got {value!r}")
    for key in ("block_private_urls", "block_local_files", "dry_run"):
        setattr(args, key, bool(getattr(args, key)))
