"""Error type and stderr logging shared by every stage of the pipeline."""

from __future__ import annotations

import sys


class ImageError(Exception):
    """An expected, reportable failure carrying a machine-readable code.

    The pipeline catches this and turns it into the ``error`` and ``error_code``
    fields of the JSON result, so callers can branch on the code instead of
    parsing the message.

    Codes currently in use: ``invalid_url``, ``unsupported_type``,
    ``download_failed``, ``too_large``, ``not_an_image``, ``missing_dependency``,
    ``model_error`` and ``empty_response``.

    Attributes:
        code: Short, stable identifier for the kind of failure.
    """

    def __init__(self, code: str, message: str):
        """Create the error.

        Args:
            code: Machine-readable failure code (see the class docstring).
            message: Human-readable explanation, used as ``str(exc)``.
        """
        super().__init__(message)
        self.code = code


def log(msg: str) -> None:
    """Write a diagnostic line to stderr, prefixed with ``[alt-text]``.

    Stdout is reserved for the single JSON result, so all logging goes to stderr.

    Args:
        msg: The message to write.
    """
    sys.stderr.write(f"[alt-text] {msg}\n")
