"""alt-text-generator — image -> alt text via a vision model.

The stable Python API (``generate_alt_text``) lands once option handling is
reworked into a settings object; until then the CLI and its JSON output are the
supported interface.
"""

from ._version import __version__
from .errors import ImageError

__all__ = ["ImageError", "__version__"]
