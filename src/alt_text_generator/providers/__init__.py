"""Model providers, and the registry that finds them by name.

Built in:

* ``ollama``: Ollama's native API (the default).
* ``openai``: any OpenAI-compatible Chat Completions API.

Other packages can add providers without changing this one, in either of two
ways:

* Call ``register_provider(MyProvider)`` before generating, or use it as a
  class decorator.
* Declare an entry point in the ``alt_text_generator.providers`` group, whose
  name is the provider name and whose value is the ``Provider`` subclass, e.g.
  in ``pyproject.toml``::

      [project.entry-points."alt_text_generator.providers"]
      mycloud = "mypackage.provider:MyCloudProvider"

Attributes:
    ENTRY_POINT_GROUP: The entry-point group scanned for third-party providers.
"""

from __future__ import annotations

from importlib.metadata import entry_points

from ..errors import ImageError, log
from .base import HTTPStatusError, ModelReply, ModelRequest, Provider, post_json
from .ollama import OllamaProvider
from .openai import OpenAIProvider

ENTRY_POINT_GROUP = "alt_text_generator.providers"

_REGISTRY: dict[str, type[Provider]] = {
    OllamaProvider.name: OllamaProvider,
    OpenAIProvider.name: OpenAIProvider,
}
_entry_points_loaded = False


def register_provider(cls: type[Provider]) -> type[Provider]:
    """Make a provider selectable by its ``name``.

    Registering a name again replaces the earlier provider, built-ins included.

    Args:
        cls: A ``Provider`` subclass with ``name`` set.

    Returns:
        ``cls`` unchanged, so this also works as a class decorator.

    Raises:
        TypeError: If ``cls`` isn't a ``Provider`` subclass or has no name.
    """
    if not (isinstance(cls, type) and issubclass(cls, Provider)) or not cls.name:
        raise TypeError("register_provider needs a Provider subclass with a name")
    _REGISTRY[cls.name.lower()] = cls
    return cls


def get_provider(name: str) -> type[Provider]:
    """Look up a provider class by name, case-insensitively.

    Args:
        name: The provider name, e.g. ``"openai"``.

    Returns:
        The ``Provider`` subclass.

    Raises:
        ImageError: ``invalid_config`` naming the available providers if none
            has that name.
    """
    key = str(name).strip().lower()
    if key not in _REGISTRY:
        _load_entry_points()
    if key not in _REGISTRY:
        raise ImageError(
            "invalid_config",
            f"unknown provider {name!r} (available: {', '.join(available_providers())})",
        )
    return _REGISTRY[key]


def available_providers() -> list[str]:
    """List every selectable provider name, third-party ones included, sorted."""
    _load_entry_points()
    return sorted(_REGISTRY)


def _load_entry_points() -> None:
    """Register providers declared by installed packages, once.

    An entry point that fails to load, or isn't a ``Provider`` subclass, is
    skipped with a warning on stderr, so one broken plugin can't stop the rest.
    Names registered in code take precedence over entry points.
    """
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name.lower() in _REGISTRY:
            continue
        try:
            cls = ep.load()
            if not cls.name:
                cls.name = ep.name
            register_provider(cls)
        except Exception as exc:  # noqa: BLE001 - a broken plugin must not break the tool
            log(f"skipping provider plugin {ep.name!r} - {type(exc).__name__}: {exc}")


__all__ = [
    "ENTRY_POINT_GROUP",
    "HTTPStatusError",
    "ModelReply",
    "ModelRequest",
    "OllamaProvider",
    "OpenAIProvider",
    "Provider",
    "available_providers",
    "get_provider",
    "post_json",
    "register_provider",
]
