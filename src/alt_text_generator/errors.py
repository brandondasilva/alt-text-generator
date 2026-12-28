"""Error type and stderr logging shared by every stage of the pipeline."""

from __future__ import annotations

import sys


class ImageError(Exception):
    """Carries a machine-readable code so a caller can route on it."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def log(msg: str) -> None:
    sys.stderr.write(f"[alt-text] {msg}\n")
