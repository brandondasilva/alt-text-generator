#!/usr/bin/env python3
"""
alt_text_generator.py — image URL -> alt text via a local Ollama vision model.

Built for Node-RED's "pythonshell in" node, but dependency-light enough to run
standalone from a shell. The description is always returned whole: nothing in
this script ever slices the text or appends "...". A character limit is a
constraint handed to the model — if a pass overshoots, the draft is fed back for
a concise rewrite until it fits.

Input : an http(s) image URL, or one compact JSON object, via argv or stdin.
        {"url":"https://...","max_chars":125,"context":"concert photography"}
Output: one JSON object on stdout. Exit code is always 0 — branch on `success`.

Precedence for every option:
    explicit CLI flag  >  JSON payload value  >  environment variable  >  default

Usage:
    python3 alt_text_generator.py "https://example.com/photo.jpg"
    python3 alt_text_generator.py "https://example.com/photo.jpg" --max-chars 125
    python3 alt_text_generator.py '{"url":"https://...","max_chars":125}'
    python3 alt_text_generator.py '{"url":"https://...","max_chars":125}' --max-chars 100
    python3 alt_text_generator.py --dry-run "https://example.com/photo.jpg"
    echo '{"url":"https://..."}' | python3 alt_text_generator.py

Environment (all optional):
    OLLAMA_HOST       http://127.0.0.1:11434 # Localhost as default
    OLLAMA_MODEL      qwen3.5:4b
    OLLAMA_KEEP_ALIVE 30m
    ALT_NUM_CTX       8192
    ALT_NUM_PREDICT   -1    (-1 = generate until the model's own stop token)
    ALT_MAX_CHARS     0     (0 = no limit)
    ALT_ATTEMPTS      3     (1 generate + up to 2 condense passes)
    ALT_TIMEOUT       300   (seconds, per model call)
    ALT_MAX_MB        25    (download size cap)
    ALT_MAX_EDGE      1028  (longest edge in px; never upscales)
    ALT_ALLOWED_EXT   jpg,jpeg,png,webp,gif,bmp,tif,tiff

Requires: Pillow (pip install pillow) and an Ollama server with a vision model.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

__version__ = "1.4.0"

try:
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 80_000_000
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


# ---------------------------------------------------------------- config -----

def _env(name: str, default):
    value = os.environ.get(name)
    return default if value is None or value == "" else value


ENV = {
    "host": _env("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
    "model": _env("OLLAMA_MODEL", "qwen3.5:4b"),
    "keep_alive": _env("OLLAMA_KEEP_ALIVE", "30m"),
    "num_ctx": int(_env("ALT_NUM_CTX", 8192)),
    "num_predict": int(_env("ALT_NUM_PREDICT", -1)),
    "max_chars": int(_env("ALT_MAX_CHARS", 0)),
    "attempts": max(1, int(_env("ALT_ATTEMPTS", 3))),
    "timeout": float(_env("ALT_TIMEOUT", 300)),
    "max_edge": int(_env("ALT_MAX_EDGE", 1028)),
    "max_bytes": int(float(_env("ALT_MAX_MB", 25)) * 1024 * 1024),
    "allowed_ext": {
        e.strip().lower().lstrip(".")
        for e in _env("ALT_ALLOWED_EXT", "jpg,jpeg,png,webp,gif,bmp,tif,tiff").split(",")
        if e.strip()
    },
}

UNSUPPORTED_IMAGE_EXT = {
    "heic": "HEIC/HEIF is not decodable here; export a JPEG/PNG version first.",
    "heif": "HEIC/HEIF is not decodable here; export a JPEG/PNG version first.",
    "avif": "AVIF is not decodable here; export a JPEG/PNG version first.",
    "svg": "SVG is vector, not a raster photo; export a JPEG/PNG version first.",
    "ico": "ICO is not a supported photo format; export a JPEG/PNG version first.",
}

NON_IMAGE_EXT = {
    "mp4", "mov", "m4v", "avi", "mkv", "webm", "wmv", "flv",
    "mp3", "wav", "flac", "aac", "m4a", "ogg",
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
    "txt", "csv", "json", "xml", "html", "htm", "zip", "gz", "tar",
}

PROMPT_TEMPLATE = """You are writing alt text for a photograph that will be published on a website and social media.

Describe this image in plain, descriptive language following these rules:
- State what is actually visible: main subject, what it is doing, the setting, and notable details (colours, objects, text that is legible).
- Be specific and concrete. Do not be poetic or interpretive.
{length_rule}
- Never begin with "Image of", "Photo of", "Picture of", "A photograph showing" or similar framing.
- No hashtags, emoji, quotation marks, markdown, or trailing commentary.
- Do not invent names, locations, brands, or identities you cannot actually see.
{extra}
Return only the description, nothing else."""

CONDENSE_TEMPLATE = """Rewrite the alt text below so that the whole description fits in {max_chars} characters or fewer.

Draft:
{draft}

Rules:
- Produce one or two complete sentences that end with normal punctuation.
- The complete result MUST be {max_chars} characters or fewer, counting spaces and punctuation.
- Keep the most important visible details: main subject, action, setting.
- Plain descriptive language. No framing like "Image of", no hashtags, no emoji, no quotes.
- Do not add facts that are not in the draft.
Return only the rewritten description, nothing else."""

PAYLOAD_URL_KEYS = ("url", "image_url", "thumbnail", "value", "payload")


class ImageError(Exception):
    """Carries a machine-readable code so a caller can route on it."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def log(msg: str) -> None:
    sys.stderr.write(f"[alt-text] {msg}\n")


# ------------------------------------------------------- input and options ---

def parse_input(raw: str | None) -> tuple[str, dict]:
    """Accept a bare URL string, or a compact JSON object as one token.

    Returns (url, options). Tolerates the token arriving wrapped in quotes, which
    some shell-spawning integrations add.
    """
    text = (raw or "").strip()
    if not text:
        raise ImageError("invalid_url", "no payload received (expected a URL or a JSON object)")
    if text[:1] in ('"', "'") and text[-1:] == text[:1]:
        text = text[1:-1].strip()

    opts: dict = {}
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ImageError(
                "invalid_url", f"payload starts with '{{' but is not valid JSON — {exc}"
            ) from None
        if not isinstance(data, dict):
            raise ImageError("invalid_url", "JSON payload must be an object")
        opts = data
        text = next(
            (data[k].strip() for k in PAYLOAD_URL_KEYS
             if isinstance(data.get(k), str) and data[k].strip()),
            "",
        )

    if not text:
        raise ImageError("invalid_url", "payload contains no image URL")
    return text, opts


# key -> (argparse attribute, caster, minimum). minimum=None means no clamping.
OPTION_SPEC = {
    "max_chars":   ("max_chars",   int,   0),
    "attempts":    ("attempts",    int,   1),
    "max_edge":    ("max_edge",    int,   64),
    "num_ctx":     ("num_ctx",     int,   1024),
    "timeout":     ("timeout",     float, 5),
    "model":       ("model",       str,   None),
    "host":        ("host",        str,   None),
    "keep_alive":  ("keep_alive",  str,   None),
    "num_predict": ("num_predict", int,   None),
}


def apply_options(args, opts: dict) -> None:
    """Merge order: explicit CLI flag > payload value > env > built-in default.

    Every argparse option defaults to None, so "still None" means the flag was not
    given on the command line and a payload value may fill it.
    """
    if opts.get("dry_run") is True:
        args.dry_run = True

    for key, (attr, caster, minimum) in OPTION_SPEC.items():
        if getattr(args, attr) is not None:      # explicit CLI flag -> wins outright
            continue
        if key not in opts or opts[key] is None or opts[key] == "":
            continue

        value = opts[key]
        if attr == "max_chars" and (isinstance(value, bool) or value in (0, "0")):
            args.max_chars = 0                   # explicit "no limit" for this request
            continue
        try:
            converted = caster(value)
        except (TypeError, ValueError):
            raise ImageError(
                "invalid_url", f"{key} must be a {caster.__name__}, got {value!r}"
            ) from None

        if attr == "num_predict":
            converted = -1 if converted < 0 else converted
        elif minimum is not None and converted < minimum:
            converted = minimum
        setattr(args, attr, converted)

    if isinstance(opts.get("context"), str) and args.context is None:
        args.context = opts["context"].strip()

    # env / default fallbacks for anything still unset
    args.max_chars = 0 if args.max_chars is None else max(0, args.max_chars)
    args.context = (args.context or "").strip()
    args.attempts = ENV["attempts"] if args.attempts is None else max(1, args.attempts)
    args.max_edge = ENV["max_edge"] if args.max_edge is None else args.max_edge
    args.num_ctx = ENV["num_ctx"] if args.num_ctx is None else args.num_ctx
    args.num_predict = ENV["num_predict"] if args.num_predict is None else args.num_predict
    args.timeout = ENV["timeout"] if args.timeout is None else args.timeout
    args.model = ENV["model"] if args.model is None else args.model
    args.host = ENV["host"] if args.host is None else str(args.host).rstrip("/")
    args.keep_alive = ENV["keep_alive"] if args.keep_alive is None else args.keep_alive


# ------------------------------------------------------- input validation -----

def validate_url(raw: str) -> str:
    """Accept only absolute http(s) URLs."""
    url = (raw or "").strip().strip('"\'')
    if not url:
        raise ImageError("invalid_url", "no URL supplied (argument, --url, or payload)")
    if url[:5].lower() == "data:":
        raise ImageError("invalid_url", "data: URLs are not supported; pass a hosted http(s) URL")
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ImageError(
            "invalid_url", f"unsupported scheme '{parsed.scheme or 'none'}' — http/https only"
        )
    if not parsed.netloc:
        raise ImageError("invalid_url", "URL has no host")
    return url


def check_extension(url: str) -> tuple[str | None, str]:
    """Gate 1: extension allowlist. Returns (ext_or_None, 'ok'|'unsniffed')."""
    path = urllib.parse.urlparse(url).path
    ext = os.path.splitext(os.path.basename(path))[1].lower().lstrip(".")

    if ext in ENV["allowed_ext"]:
        return ext, "ok"
    if ext in UNSUPPORTED_IMAGE_EXT:
        raise ImageError("unsupported_type", f".{ext} rejected — {UNSUPPORTED_IMAGE_EXT[ext]}")
    if ext in NON_IMAGE_EXT:
        raise ImageError("unsupported_type", f"'.{ext}' is not an image file")
    # No extension (media IDs, signed URLs) or unknown -> let the bytes decide.
    return (ext or None), "unsniffed"


# ------------------------------------------------------------ downloading -----

def fetch_image(url: str, max_bytes: int, timeout: float = 60.0) -> tuple[bytes, str, str]:
    """Stream the image into memory. Nothing is written to disk."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"alt-text-generator/{__version__}", "Accept": "image/*,*/*;q=0.8"},
    )
    chunks, total = [], 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "") or ""
            final_url = resp.geturl()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ImageError(
                        "too_large",
                        f"image exceeds {max_bytes // (1024 * 1024)}MB cap — "
                        "raise ALT_MAX_MB or pass a smaller/thumbnail URL",
                    )
                chunks.append(chunk)
    except urllib.error.HTTPError as exc:
        raise ImageError("download_failed", f"HTTP {exc.code} fetching image — {exc.reason}") from None
    except urllib.error.URLError as exc:
        raise ImageError("download_failed", f"cannot reach host — {exc.reason}") from None
    except TimeoutError:
        raise ImageError("download_failed", "timed out downloading image") from None

    data = b"".join(chunks)
    if not data:
        raise ImageError("download_failed", "server returned 0 bytes")
    if not ctype.startswith("image"):
        log(f"warning: Content-Type is '{ctype or 'none'}' — verifying bytes instead")
    return data, ctype, final_url


SIGNATURES = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
    (b"II*\x00", "tiff"),
    (b"MM\x00*", "tiff"),
)


def sniff_image(head: bytes) -> str | None:
    """Gate 2: real file signature. Catches HTML error pages and video bodies."""
    for sig, kind in SIGNATURES:
        if head.startswith(sig):
            return kind
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        raise ImageError("unsupported_type", "URL returned a video container (MP4/MOV), not an image")
    if head[:4] == b"%PDF":
        raise ImageError("unsupported_type", "URL returned a PDF, not an image")
    return None


# --------------------------------------------------------------- resizing -----

def prepare_image(raw: bytes, max_edge: int) -> tuple[bytes, dict]:
    """Downscale so the long edge is <= max_edge (never upscales). Returns JPEG bytes."""
    if not _HAS_PIL:
        raise ImageError("missing_dependency", "Pillow is not installed for this interpreter")

    try:
        with Image.open(io.BytesIO(raw)) as img:
            src = {"width": img.width, "height": img.height, "format": img.format}
            if img.format == "JPEG":                       # fast scaled decode on weak CPUs
                img.draft("RGB", (max_edge, max_edge))
            img = ImageOps.exif_transpose(img) or img      # honour phone orientation

            w, h = img.size
            scale = max_edge / float(max(w, h))
            if scale < 1.0:
                img = img.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS
                )

            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
                flat = Image.new("RGB", img.size, (255, 255, 255))
                flat.paste(img, mask=img.split()[-1])
                img = flat
            elif img.mode != "RGB":
                img = img.convert("RGB")

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85, optimize=True, progressive=True)
            meta = {
                "source_format": src["format"],
                "source_width": src["width"],
                "source_height": src["height"],
                "width": img.width,
                "height": img.height,
                "bytes": buf.tell(),
                "resized": scale < 1.0,
                "scale": round(scale, 4) if scale < 1.0 else 1.0,
            }
            return buf.getvalue(), meta
    except ImageError:
        raise
    except Exception as exc:
        raise ImageError(
            "not_an_image", f"could not decode image data — {type(exc).__name__}: {exc}"
        ) from None


# ----------------------------------------------------------------- model -----

THINK_RE = re.compile(r"<think(?:ing)?>.*?(?:</think(?:ing)?>|$)", re.S | re.I)
PREFIX_RE = re.compile(r"^(?:alt[\s-]*text|image description|description)\s*[:\-]\s*", re.I)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
ELLIPSIS_RE = re.compile(r"(?:\s*(?:\.{3,}|\u2026))+$")


def clean_text(text: str) -> str:
    """Strip reasoning blocks, emoji, markdown, framing and any trailing ellipsis.
    Presentation only — the body is never shortened."""
    text = THINK_RE.sub("", text or "")
    text = EMOJI_RE.sub("", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = " ".join(text.replace("\u201c", '"').replace("\u201d", '"').split())
    text = PREFIX_RE.sub("", text).strip()
    text = ELLIPSIS_RE.sub("", text).strip().strip('"\'').strip()
    if text and text[-1] not in ".!?":
        text += "."          # never leave a description ending mid-sentence
    return text


def _length_rule(max_chars: int) -> str:
    if max_chars > 0:
        return (f"- The complete description MUST be {max_chars} characters or fewer, "
                "counting spaces and punctuation. Write one or two complete sentences that fit "
                "inside that budget. Never exceed it and never trail off.")
    return ("- Write two or three complete sentences. "
            "Finish every sentence you start; never trail off.")


def _limit_tokens(max_chars: int) -> int:
    """Token ceiling derived from a character budget (~3 chars/token, plus slack).
    Only stops runaway output; overshoot is fixed by a condense pass, never a cut."""
    return max(48, int(max_chars / 3) + 16)


def call_ollama(prompt: str, *, image_b64: str | None, model: str, host: str,
                keep_alive: str, timeout: float, num_ctx: int,
                num_predict: int, temperature: float = 0.2) -> tuple[str, dict]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,             # suppress reasoning output; drop if your build 400s
        "keep_alive": keep_alive,   # keeps the model warm between calls
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": num_predict,   # -1 = unlimited; stop on the model's end token
            "num_ctx": num_ctx,
            "repeat_penalty": 1.05,
        },
    }
    if image_b64:
        payload["images"] = [image_b64]

    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise ImageError("model_error", f"Ollama HTTP {exc.code} — {detail}") from None
    except urllib.error.URLError as exc:
        raise ImageError("model_error", f"cannot reach Ollama at {host} — {exc.reason}") from None
    except TimeoutError:
        raise ImageError("model_error", f"model call exceeded {timeout:.0f}s") from None

    raw = (body.get("response") or "").strip() or str(body.get("thinking") or "").strip()
    metrics = {
        "done_reason": body.get("done_reason"),                  # "stop" = finished naturally
        "hit_token_cap": body.get("done_reason") == "length",
        "eval_count": body.get("eval_count"),
        "prompt_eval_count": body.get("prompt_eval_count"),
        "total_duration_ms": round((body.get("total_duration") or 0) / 1e6) or None,
        "load_duration_ms": round((body.get("load_duration") or 0) / 1e6) or None,
        "num_ctx": num_ctx,
    }
    return raw, metrics


# ------------------------------------------------------------------ main -----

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


def read_payload() -> str | None:
    """Only consulted when argv carries no URL — i.e. stdin-pipe style invocation."""
    if sys.stdin is None or sys.stdin.isatty():
        return None
    return sys.stdin.read().strip() or None


def main() -> dict:
    args = parse_args(sys.argv[1:])

    output = {
        "success": False,
        "alt_text": "",
        "char_count": 0,
        "max_chars": None,
        "over_limit": False,
        "complete": False,
        "warning": None,
        "error": None,
        "error_code": None,
        "source_url": None,
        "model": None,
        "version": __version__,
        "image": {},
        "ollama": {},
        "attempts": [],
        "effective_options": {},
        "timings_ms": {},
    }
    started = time.perf_counter()

    try:
        # 1. input + options: JSON token, bare URL, and/or CLI flags
        raw_payload = args.url_flag or args.url or read_payload()
        url_raw, opts = parse_input(raw_payload)
        apply_options(args, opts)

        output["model"] = args.model
        output["max_chars"] = args.max_chars or None
        output["effective_options"] = {
            "max_chars": args.max_chars or None,
            "context": args.context or None,
            "attempts": args.attempts,
            "max_edge": args.max_edge,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "timeout": args.timeout,
            "keep_alive": args.keep_alive,
            "host": args.host,
            "model": args.model,
            "dry_run": bool(args.dry_run),
        }

        url = validate_url(url_raw)
        output["source_url"] = url
        declared_ext, decision = check_extension(url)

        # 2. download (size-capped stream, memory only)
        t0 = time.perf_counter()
        image_bytes, ctype, final_url = fetch_image(url, ENV["max_bytes"])
        output["timings_ms"]["download"] = round((time.perf_counter() - t0) * 1000)

        # 3. confirm by file signature, not just by URL
        sniffed = sniff_image(image_bytes[:16])
        if sniffed is None:
            raise ImageError(
                "not_an_image",
                f"downloaded bytes are not a recognised image (Content-Type '{ctype or 'none'}')",
            )
        if decision == "unsniffed" and sniffed not in ENV["allowed_ext"]:
            raise ImageError("unsupported_type", f"actual format '{sniffed}' is not in the allowlist")
        output["source_url"] = final_url or url

        # 4. downscale for the model
        t0 = time.perf_counter()
        prepared, meta = prepare_image(image_bytes, args.max_edge)
        meta["source_format"] = meta.get("source_format") or sniffed.upper()
        meta["content_type"] = ctype or None
        meta["declared_ext"] = declared_ext
        output["image"] = meta
        output["timings_ms"]["resize"] = round((time.perf_counter() - t0) * 1000)

        if args.dry_run:
            output["success"] = True
            output["timings_ms"]["total"] = round((time.perf_counter() - started) * 1000)
            return output

        # 5. generate, then condense if the model overshoots the requested budget
        hint = f"- Context hint: {args.context.strip()}.\n" if args.context.strip() else ""
        prompt = PROMPT_TEMPLATE.format(length_rule=_length_rule(args.max_chars), extra=hint)
        image_b64 = base64.b64encode(prepared).decode("ascii")
        num_predict = _limit_tokens(args.max_chars) if args.max_chars else args.num_predict
        num_ctx = args.num_ctx

        text, metrics = "", {}
        model_started = time.perf_counter()

        for attempt in range(1, args.attempts + 1):
            fresh = attempt == 1
            if fresh:
                raw, metrics = call_ollama(
                    prompt, image_b64=image_b64, model=args.model, host=args.host,
                    keep_alive=args.keep_alive, timeout=args.timeout,
                    num_ctx=num_ctx, num_predict=num_predict,
                )
            elif args.max_chars:
                # text-only rewrite of our own draft — no image, no vision prefill cost
                raw, metrics = call_ollama(
                    CONDENSE_TEMPLATE.format(max_chars=args.max_chars, draft=text),
                    image_b64=None, model=args.model, host=args.host,
                    keep_alive=args.keep_alive, timeout=args.timeout,
                    num_ctx=max(2048, num_ctx), num_predict=num_predict, temperature=0.15,
                )
            else:
                # no limit set: the only stop can be the context window, so widen it
                num_ctx *= 2
                raw, metrics = call_ollama(
                    prompt, image_b64=image_b64, model=args.model, host=args.host,
                    keep_alive=args.keep_alive, timeout=args.timeout,
                    num_ctx=num_ctx, num_predict=num_predict,
                )

            candidate = clean_text(raw)
            fits = not args.max_chars or len(candidate) <= args.max_chars
            finished = metrics.get("done_reason") != "length"
            metrics.update({
                "attempt": attempt,
                "chars": len(candidate),
                "fit": fits,
                "kind": "generate" if fresh else "condense",
            })
            output["attempts"].append({
                k: metrics.get(k) for k in
                ("attempt", "kind", "chars", "fit", "done_reason", "eval_count", "total_duration_ms")
            })

            if candidate:
                text = candidate
            if text and fits and finished:
                break

            if (time.perf_counter() - model_started) > args.timeout * 1.5:
                log("stopping retries — time budget spent")
                break

        output["timings_ms"]["model"] = round((time.perf_counter() - model_started) * 1000)
        output["ollama"] = metrics

        # 6. return the text exactly as produced — no cap, no cut, no ellipsis
        if not text:
            raise ImageError("empty_response", "model returned no usable description")

        output["alt_text"] = text
        output["char_count"] = len(text)
        output["complete"] = metrics.get("done_reason") != "length"

        if args.max_chars and len(text) > args.max_chars:
            output["over_limit"] = True
            output["warning"] = (
                f"model did not fit the {args.max_chars}-char budget after "
                f"{len(output['attempts'])} attempt(s); returned the full {len(text)} chars "
                "untruncated — raise --attempts or loosen --max-chars"
            )
            log(output["warning"])
        elif not output["complete"]:
            output["warning"] = (
                f"generation ended at the context limit (num_ctx={metrics.get('num_ctx')}); "
                "text is complete as returned but may be shorter than intended"
            )
            log(output["warning"])

        output["success"] = True

    except ImageError as exc:
        output["error"] = str(exc)
        output["error_code"] = exc.code
        log(f"{exc.code}: {exc}")
    except Exception as exc:  # noqa: BLE001 — never raise into the caller
        output["error"] = f"{type(exc).__name__}: {exc}"
        output["error_code"] = "unexpected"
        log(output["error"])

    output["timings_ms"]["total"] = round((time.perf_counter() - started) * 1000)
    return output


if __name__ == "__main__":
    sys.stdout.write(json.dumps(main()))
