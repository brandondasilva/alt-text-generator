"""Error type and stderr logging shared by every stage of the pipeline."""

from __future__ import annotations

import sys


class ImageError(Exception):
    """An expected, reportable failure carrying a machine-readable code.

    The pipeline catches this and turns it into the ``error`` and ``error_code``
    fields of the JSON result, so callers can branch on the code instead of
    parsing the message.

    Codes currently in use:

    * ``invalid_config``: a setting can't be used: an environment variable or
      ``Settings`` value can't be parsed, the provider is unknown, the host is
      malformed, or no model is set for a provider without a default one.
    * ``invalid_url``: the input is empty, malformed, or not a usable source
      (bad JSON, unsupported URL scheme, malformed ``data:`` URL).
    * ``blocked``: refused by a security setting (a private-network URL or
      redirect, a local file, or a payload trying to change the host or
      provider), or a redirect to a non-http(s) URL.
    * ``file_not_found``: a local path or ``file://`` URL points at nothing.
    * ``file_unreadable``: a local path exists but isn't a readable, non-empty
      regular file.
    * ``unsupported_type``: the extension, media type or actual format isn't
      accepted.
    * ``download_failed``: an HTTP error, connection failure or empty response.
    * ``too_large``: the image exceeds the size cap.
    * ``not_an_image``: the bytes aren't a recognisable or decodable image.
    * ``missing_dependency``: Pillow isn't installed.
    * ``model_error``: the model server failed or couldn't be reached.
    * ``empty_response``: the model returned no usable text.

    Attributes:
        code: Short, stable identifier for the kind of failure.
        result: The full result dict, when raised by
            ``generate_alt_text(..., raise_on_error=True)``; otherwise ``None``.
    """

    def __init__(self, code: str, message: str, *, result: dict | None = None):
        """Create the error.

        Args:
            code: Machine-readable failure code (see the class docstring).
            message: Human-readable explanation, used as ``str(exc)``.
            result: The full result dict, if there is one.
        """
        super().__init__(message)
        self.code = code
        self.result = result


def log(msg: str) -> None:
    """Write a diagnostic line to stderr, prefixed with ``[alt-text]``.

    Stdout is reserved for the single JSON result, so all logging goes to stderr.

    Args:
        msg: The message to write.
    """
    sys.stderr.write(f"[alt-text] {msg}\n")
