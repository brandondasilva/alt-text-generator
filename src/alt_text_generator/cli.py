"""Command-line entry point: `alt-text`, `python -m alt_text_generator`, or the root script.

Input : one image source, or one compact JSON object, via argv or stdin.
        A source is an http(s) URL, a local file path, a file:// URL, or a
        data: URL. Raw image bytes can also be piped to stdin.
        {"url":"https://...","max_chars":125,"context":"concert photography"}
        {"path":"~/Pictures/photo.jpg","max_chars":125}
Output: one JSON object on stdout, always, including on failure.
Exit  : 0 on success, 1 on failure (branch on `success` either way). Pass
        --exit-zero or set ALT_EXIT_ZERO=1 to always exit 0, for runners that
        treat a non-zero status as a crash. The legacy root script always
        exits 0. Invalid command-line flags exit 2 with a usage message.

Usage:
    alt-text "https://example.com/photo.jpg"
    alt-text "https://example.com/photo.jpg" --max-chars 125
    alt-text "https://example.com/photo.jpg" --target both
    alt-text "https://example.com/photo.jpg" --target both --max-chars-web 125 --max-chars-social 400
    alt-text ~/Pictures/photo.jpg
    alt-text "file:///home/me/Pictures/photo.jpg"
    alt-text "data:image/png;base64,iVBORw0KGgo..."
    alt-text '{"url":"https://...","max_chars":125}'
    alt-text '{"url":"https://...","max_chars":125}' --max-chars 100
    alt-text --dry-run "https://example.com/photo.jpg"
    echo '{"path":"photo.jpg"}' | alt-text
    alt-text < photo.jpg

    alt-text photo.jpg --provider openai --model <name>   (key in OPENAI_API_KEY)

Large data: URLs are best sent on stdin (inside a JSON payload or alone):
operating systems limit the size of a single command-line argument.

API keys are read only from the environment (ALT_API_KEY, or the provider's own
variable such as OPENAI_API_KEY), never from a flag, where other users of the
machine could see them in the process list, and never from a payload.

For input you don't control (webhooks, forms, bots), use --block-private-urls
and --block-local-files (or their ALT_* variables); see `network`.
"""

from __future__ import annotations

import argparse
import json
import sys

from ._version import __version__
from .config import DEFAULTS, load_env
from .errors import ImageError
from .pipeline import run as run_pipeline
from .prompts import TARGET_CHOICES
from .providers import OllamaProvider, available_providers


def parse_args(argv):
    """Parse command-line arguments.

    Options that a payload or the environment may also set default to ``None``
    so ``options.apply_options`` can tell an explicit flag apart from one that
    was never given. On/off switches default to ``False``.

    Args:
        argv: Argument list, without the program name.

    Returns:
        The parsed ``argparse.Namespace``.

    Raises:
        SystemExit: On ``--help``, ``--version``, or invalid arguments (argparse
            exits with status 2 for the latter).
    """
    d = DEFAULTS
    p = argparse.ArgumentParser(
        description="Generate full alt text for an image (URL, local file, or data: URL) "
                    "with a vision model: local Ollama by default, or any OpenAI-compatible "
                    "API. With no source argument, reads a source, JSON payload, or raw "
                    "image bytes from stdin.",
        epilog="Precedence: CLI flag > JSON payload value > environment variable > default. "
               "API keys come from the environment only: ALT_API_KEY, or the provider's own "
               "variable (OPENAI_API_KEY for openai). "
               "Exit status: 0 on success, 1 on failure (see --exit-zero).",
    )
    p.add_argument("url", nargs="?", metavar="source",
                   help="http(s) URL, file path, file:// URL, data: URL, or one compact JSON object")
    p.add_argument("--url", dest="url_flag", metavar="SOURCE",
                   help="same as the positional source (alternative form)")

    text = p.add_argument_group("description")
    text.add_argument("--target", type=str.lower, choices=TARGET_CHOICES, default=None,
                      help=f"where the alt text will be published: web (concise), social (fuller, "
                           f"transcribes text), or both for one of each (env ALT_TARGET, "
                           f"default {d['target']})"),
    text.add_argument("--max-chars", type=int, default=None,
                      help="0 = no limit; >0 = the model must produce text that fits, never cut "
                           "afterwards (env ALT_MAX_CHARS, default 0)")
    text.add_argument("--max-chars-web", type=int, default=None,
                      help="limit for the web description only, overriding --max-chars; 0 = no limit "
                           "(env ALT_MAX_CHARS_WEB)")
    text.add_argument("--max-chars-social", type=int, default=None,
                      help="limit for the social description only, overriding --max-chars; 0 = no limit "
                           "(env ALT_MAX_CHARS_SOCIAL)")
    text.add_argument("--context", default=None, help="optional hint, e.g. 'concert photography'")
    text.add_argument("--allow-unicode", action="store_true", default=None,
                      help="keep accents, other scripts and typographic punctuation; by default the "
                           "alt text is plain ASCII (env ALT_ALLOW_UNICODE)")
    text.add_argument("--attempts", type=int, default=None,
                      help=f"max model calls when fitting --max-chars "
                           f"(env ALT_ATTEMPTS, default {d['attempts']})")

    model = p.add_argument_group("model")
    model.add_argument("--provider", default=None,
                       help=f"model provider: {', '.join(available_providers())} "
                            f"(env ALT_PROVIDER, default {d['provider']})")
    model.add_argument("--model", default=None,
                       help=f"model name (env ALT_MODEL; for ollama also OLLAMA_MODEL, default "
                            f"{OllamaProvider.default_model}; openai has no default)")
    model.add_argument("--host", default=None,
                       help=f"the provider's base URL (env ALT_HOST; for ollama also OLLAMA_HOST, "
                            f"default {OllamaProvider.default_host}; for openai also OPENAI_BASE_URL)")
    model.add_argument("--keep-alive", default=None,
                       help=f"how long Ollama keeps the model loaded (env OLLAMA_KEEP_ALIVE, "
                            f"default {d['keep_alive']})")
    model.add_argument("--num-ctx", type=int, default=None,
                       help=f"Ollama context window (env ALT_NUM_CTX, default {d['num_ctx']})")
    model.add_argument("--num-predict", type=int, default=None,
                       help="token cap; -1 = none. Default: none, or derived from --max-chars "
                            "(env ALT_NUM_PREDICT)")
    model.add_argument("--timeout", type=float, default=None,
                       help=f"seconds per model call (env ALT_TIMEOUT, default {d['timeout']:g})")

    image = p.add_argument_group("image")
    image.add_argument("--max-edge", type=int, default=None,
                       help=f"longest edge in px sent to the model (env ALT_MAX_EDGE, "
                            f"default {d['max_edge']})")
    image.add_argument("--max-mb", type=float, default=None,
                       help=f"size cap for the image (env ALT_MAX_MB, default {d['max_mb']:g})")
    image.add_argument("--fetch-timeout", type=float, default=None,
                       help=f"seconds for downloading an image URL (env ALT_FETCH_TIMEOUT, "
                            f"default {d['fetch_timeout']:g})")

    safety = p.add_argument_group("security (for input you don't control)")
    safety.add_argument("--block-private-urls", action="store_true",
                        help="refuse image URLs that resolve to private, loopback or link-local "
                             "addresses, and stop payloads changing --host (env ALT_BLOCK_PRIVATE_URLS)")
    safety.add_argument("--block-local-files", action="store_true",
                        help="refuse local paths and file:// URLs (env ALT_BLOCK_LOCAL_FILES)")

    run_opts = p.add_argument_group("run")
    run_opts.add_argument("--dry-run", action="store_true",
                          help="validate + resize only, skip the model")
    run_opts.add_argument("--exit-zero", action="store_true",
                          help="exit with status 0 even on failure (env ALT_EXIT_ZERO)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    """Run the tool and return the result instead of printing it.

    Args:
        argv: Argument list without the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The result dict described in ``pipeline._run``. For use from Python,
        prefer ``generate_alt_text``, which takes settings as arguments.
    """
    return run_pipeline(parse_args(sys.argv[1:] if argv is None else argv))


def run(argv=None, *, exit_zero: bool = False) -> int:
    """Console-script entry point: print the JSON result to stdout.

    The JSON is written without a trailing newline.

    Args:
        argv: Argument list without the program name. Defaults to
            ``sys.argv[1:]``.
        exit_zero: Always return ``0``, as the legacy root script does. The
            ``--exit-zero`` flag and ``ALT_EXIT_ZERO`` have the same effect.

    Returns:
        The process exit status: ``0`` on success, ``1`` on failure.
    """
    args = parse_args(sys.argv[1:] if argv is None else argv)
    result = run_pipeline(args)
    sys.stdout.write(json.dumps(result))
    if result["success"] or exit_zero or args.exit_zero or _exit_zero_from_env():
        return 0
    return 1


def _exit_zero_from_env() -> bool:
    """Read ``ALT_EXIT_ZERO``, treating an unparseable environment as "not set"."""
    try:
        return load_env()["exit_zero"]
    except ImageError:
        return False


if __name__ == "__main__":
    sys.exit(run())
