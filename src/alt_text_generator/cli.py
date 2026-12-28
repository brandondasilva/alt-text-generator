"""Command-line entry point: `alt-text`, `python -m alt_text_generator`, or the root script.

Input : one image source, or one compact JSON object, via argv or stdin.
        A source is an http(s) URL, a local file path, a file:// URL, or a
        data: URL. Raw image bytes can also be piped to stdin.
        {"url":"https://...","max_chars":125,"context":"concert photography"}
        {"path":"~/Pictures/photo.jpg","max_chars":125}
Output: one JSON object on stdout. Exit code is always 0 — branch on `success`.

Usage:
    alt-text "https://example.com/photo.jpg"
    alt-text "https://example.com/photo.jpg" --max-chars 125
    alt-text ~/Pictures/photo.jpg
    alt-text "file:///home/me/Pictures/photo.jpg"
    alt-text "data:image/png;base64,iVBORw0KGgo..."
    alt-text '{"url":"https://...","max_chars":125}'
    alt-text '{"url":"https://...","max_chars":125}' --max-chars 100
    alt-text --dry-run "https://example.com/photo.jpg"
    echo '{"path":"photo.jpg"}' | alt-text
    alt-text < photo.jpg

Large data: URLs are best sent on stdin (inside a JSON payload or alone):
operating systems limit the size of a single command-line argument.
"""

from __future__ import annotations

import argparse
import json
import sys

from ._version import __version__
from .config import ENV
from .pipeline import run as run_pipeline


def parse_args(argv):
    """Parse command-line arguments.

    Every option defaults to ``None`` so ``options.apply_options`` can tell an
    explicit flag apart from one that was never given.

    Args:
        argv: Argument list, without the program name.

    Returns:
        The parsed ``argparse.Namespace``.

    Raises:
        SystemExit: On ``--help``, ``--version``, or invalid arguments (argparse
            exits with status 2 for the latter).
    """
    p = argparse.ArgumentParser(
        description="Generate full alt text for an image (URL, local file, or data: URL) "
                    "via a local Ollama model. With no source argument, reads a source, "
                    "JSON payload, or raw image bytes from stdin.",
        epilog="Precedence: CLI flag > JSON payload value > environment variable > default.",
    )
    p.add_argument("url", nargs="?", metavar="source",
                   help="http(s) URL, file path, file:// URL, data: URL, or one compact JSON object")
    p.add_argument("--url", dest="url_flag", metavar="SOURCE",
                   help="same as the positional source (alternative form)")
    p.add_argument("--max-chars", type=int, default=None,
                   help="0 = no limit; >0 = the model must produce text that fits "
                        "(never cut afterwards)")
    p.add_argument("--context", default=None, help="optional hint, e.g. 'concert photography'")
    p.add_argument("--model", default=None, help=f"model name (default {ENV['model']})")
    p.add_argument("--host", default=None, help=f"Ollama base URL (default {ENV['host']})")
    p.add_argument("--keep-alive", default=None, help=f"model residency (default {ENV['keep_alive']})")
    p.add_argument("--max-edge", type=int, default=None,
                   help=f"longest edge in px (default {ENV['max_edge']})")
    p.add_argument("--num-ctx", type=int, default=None,
                   help=f"context window (default {ENV['num_ctx']})")
    p.add_argument("--num-predict", type=int, default=None,
                   help="-1 (default) = generate until the model stops naturally")
    p.add_argument("--attempts", type=int, default=None,
                   help=f"max model calls when fitting --max-chars (default {ENV['attempts']})")
    p.add_argument("--timeout", type=float, default=None,
                   help=f"seconds per model call (default {ENV['timeout']:g})")
    p.add_argument("--dry-run", action="store_true", help="validate + resize only, skip the model")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    """Run the tool and return the result instead of printing it.

    Args:
        argv: Argument list without the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The result dict described in ``pipeline.run``.
    """
    args = parse_args(sys.argv[1:] if argv is None else argv)
    return run_pipeline(args)


def run(argv=None) -> int:
    """Console-script entry point: print the JSON result to stdout.

    The JSON is written without a trailing newline. Failures are reported inside
    the JSON, so the exit status is always 0.

    Args:
        argv: Argument list without the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The process exit status, always ``0``.
    """
    sys.stdout.write(json.dumps(main(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(run())
