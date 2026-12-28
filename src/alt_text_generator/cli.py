"""Command-line entry point: `alt-text`, `python -m alt_text_generator`, or the root script.

Input : an http(s) image URL, or one compact JSON object, via argv or stdin.
        {"url":"https://...","max_chars":125,"context":"concert photography"}
Output: one JSON object on stdout. Exit code is always 0 — branch on `success`.

Usage:
    alt-text "https://example.com/photo.jpg"
    alt-text "https://example.com/photo.jpg" --max-chars 125
    alt-text '{"url":"https://...","max_chars":125}'
    alt-text '{"url":"https://...","max_chars":125}' --max-chars 100
    alt-text --dry-run "https://example.com/photo.jpg"
    echo '{"url":"https://..."}' | alt-text
"""

from __future__ import annotations

import argparse
import json
import sys

from ._version import __version__
from .config import ENV
from .pipeline import run as run_pipeline


def parse_args(argv):
    """Every option defaults to None so apply_options() can tell an explicit CLI
    flag apart from an untouched default."""
    p = argparse.ArgumentParser(
        description="Generate full alt text for an image URL via a local Ollama model.",
        epilog="Precedence: CLI flag > JSON payload value > environment variable > default.",
    )
    p.add_argument("url", nargs="?", help="http(s) URL, or one compact JSON object")
    p.add_argument("--url", dest="url_flag", help="http(s) URL or JSON object (alternative form)")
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
    """Parse argv (defaults to sys.argv[1:]) and return the result dict."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    return run_pipeline(args)


def run(argv=None) -> int:
    """Console-script entry: write the JSON result to stdout. Always returns 0."""
    sys.stdout.write(json.dumps(main(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(run())
