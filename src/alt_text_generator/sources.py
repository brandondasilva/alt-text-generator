"""Where image bytes come from: URL validation, extension gate and download.

Attributes:
    UNSUPPORTED_IMAGE_EXT: Image extensions that are rejected up front, mapped
        to the advice shown to the user.
    NON_IMAGE_EXT: Extensions that are clearly not images (video, audio,
        documents, archives) and are rejected without downloading.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.parse
import urllib.request

from ._version import __version__
from .config import ENV
from .errors import ImageError, log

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


def validate_url(raw: str) -> str:
    """Normalise and check that the input is an absolute http(s) URL.

    Surrounding whitespace and quotes are stripped, and a protocol-relative URL
    (``//host/path``) is upgraded to ``https:``.

    Args:
        raw: The URL string taken from the input.

    Returns:
        The cleaned URL.

    Raises:
        ImageError: ``invalid_url`` if the URL is empty, is a ``data:`` URL, uses
            a scheme other than http/https, or has no host.
    """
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
    """Gate 1: judge the file type from the URL path's extension.

    Allowed extensions (``ENV["allowed_ext"]``) pass. Known-unsupported image
    types and known non-image types are rejected before any download. Anything
    else, including no extension at all (media IDs, signed URLs), is left for
    the byte signature check after download to decide.

    Args:
        url: A validated http(s) URL. The query string is ignored.

    Returns:
        ``(ext, decision)``: ``ext`` is the lowercase extension without a dot, or
        ``None`` if there is none. ``decision`` is ``"ok"`` for an allowed
        extension or ``"unsniffed"`` when the bytes must decide.

    Raises:
        ImageError: ``unsupported_type`` for a rejected extension.
    """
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


def fetch_image(url: str, max_bytes: int, timeout: float = 60.0) -> tuple[bytes, str, str]:
    """Download the image into memory, enforcing a size cap. Nothing touches disk.

    Redirects are followed. A non-image Content-Type only logs a warning, because
    the byte signature check that follows is what decides.

    Args:
        url: A validated http(s) URL.
        max_bytes: Abort once the body grows past this many bytes.
        timeout: Socket timeout in seconds for connecting and each read.

    Returns:
        ``(data, content_type, final_url)``: the body bytes, the response
        Content-Type header (``""`` if absent), and the URL after redirects.

    Raises:
        ImageError: ``too_large`` if the body exceeds ``max_bytes``;
            ``download_failed`` on an HTTP error status, a connection failure,
            a timeout, or an empty body.
    """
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
