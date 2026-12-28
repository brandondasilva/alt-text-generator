"""Allows ``python -m alt_text_generator``; same behaviour as the ``alt-text`` command."""

import sys

from .cli import run

sys.exit(run())
