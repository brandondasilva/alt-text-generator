"""alt-text-generator: image -> alt text via a vision model.

Python API::

    from alt_text_generator import generate_alt_text

    result = generate_alt_text("photo.jpg", max_chars=125)
    print(result["alt_text"] if result["success"] else result["error"])

See ``api`` for ``generate_alt_text`` and ``Settings``, and ``providers`` for
adding a model provider of your own. The command line (``alt-text``) prints the
same result as JSON.
"""

from ._version import __version__
from .api import AltTextResult, Settings, generate_alt_text
from .errors import ImageError
from .providers import (
    ModelReply,
    ModelRequest,
    Provider,
    available_providers,
    register_provider,
)

__all__ = [
    "AltTextResult",
    "ImageError",
    "ModelReply",
    "ModelRequest",
    "Provider",
    "Settings",
    "__version__",
    "available_providers",
    "generate_alt_text",
    "register_provider",
]
