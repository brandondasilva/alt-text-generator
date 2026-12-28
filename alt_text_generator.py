#!/usr/bin/env python3
"""Compatibility shim for the original single-file script.

Existing callers (e.g. a Node-RED "pythonshell in" node) can keep running
`python3 alt_text_generator.py ...` with the same arguments, stdin and JSON output,
and, as before, an exit status of 0 even when the request fails.
The code now lives in the `alt_text_generator` package under src/; prefer the
`alt-text` command or `python -m alt_text_generator` for new integrations.

Temporary: this file will be removed before the first public release.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")

# This file shares its name with the package: drop its own directory from the
# import path so `import alt_text_generator` finds the package, then prefer the
# copy in ./src (works without installing) over any installed one.
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
if os.path.isdir(_SRC):
    sys.path.insert(0, _SRC)

if __name__ == "__main__":
    from alt_text_generator.cli import run

    sys.exit(run(exit_zero=True))  # the original script always exited 0
