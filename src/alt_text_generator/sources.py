"""Where image bytes come from: web URLs, local files, ``data:`` URLs and raw bytes.

Loading happens in three steps so the caller can report what was requested
even when a later step fails:

1. ``resolve_source`` works out what kind of source the input is and normalises
   it, without reading anything.
2. ``check_source_policy`` refuses source types that have been switched off,
   and ``gate_source`` applies the extension (or ``data:`` media type) gate, so
   clearly wrong types are rejected before any download or read.
3. ``load_source`` reads the bytes (download, file read or decode), enforcing the
   size cap and, optionally, the private-network block for URLs.

Attributes:
    SOURCE_TYPES: Every value ``ImageSource.source_type`` can take.
    UNSUPPORTED_IMAGE_EXT: Image extensions that are rejected when no decoder
        for them is available, mapped to the advice shown to the user.
    NON_IMAGE_EXT: Extensions that are clearly not images (video, audio,
        documents, archives) and are rejected without reading the file.
    MEDIA_TYPE_EXT: Image media types (as used in ``data:`` URLs) mapped to the
        file extension they correspond to.
"""

from __future__ import annotations

import base64
import binascii
import mimetypes
import os
import re
import stat
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from ._version import __version__
from .errors import ImageError, log
from .imaging import optional_decoder_exts
from .network import build_opener

SOURCE_TYPES = ("url", "file", "data", "bytes")

UNSUPPORTED_IMAGE_EXT = {
    "heic": "HEIC/HEIF needs the optional decoder: pip install 'alt-text-generator[heif]' "
            "(or export a JPEG/PNG version).",
    "heif": "HEIC/HEIF needs the optional decoder: pip install 'alt-text-generator[heif]' "
            "(or export a JPEG/PNG version).",
    "avif": "AVIF needs a Pillow build with AVIF support (upgrade Pillow, "
            "or export a JPEG/PNG version).",
    "svg": "SVG is vector, not a raster photo; export a JPEG/PNG version first.",
    "ico": "ICO is not a supported photo format; export a JPEG/PNG version first.",
}

NON_IMAGE_EXT = {
    "mp4", "mov", "m4v", "avi", "mkv", "webm", "wmv", "flv",
    "mp3", "wav", "flac", "aac", "m4a", "ogg",
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
    "txt", "csv", "json", "xml", "html", "htm", "zip", "gz", "tar",
}

MEDIA_TYPE_EXT = {
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/pjpeg": "jpg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
    "image/bmp": "bmp",
    "image/x-ms-bmp": "bmp",
    "image/tiff": "tiff",
    "image/heic": "heic",
    "image/heif": "heif",
    "image/avif": "avif",
    "image/svg+xml": "svg",
    "image/x-icon": "ico",
    "image/vnd.microsoft.icon": "ico",
}

_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_LOOKS_LIKE_DOMAIN_RE = re.compile(r"^[\w-]+(?:\.[\w-]+)+(?:[/:?#]|$)")


@dataclass
class ImageSource:
    """A resolved image source: what to read, before anything has been read.

    Attributes:
        source_type: ``"url"``, ``"file"``, ``"data"`` or ``"bytes"``.
        location: What ``source_url`` reports: the normalised URL, the absolute
            file path, or ``None`` for ``data:`` URLs and raw bytes (which would
            only echo the image back).
        value: What ``load_source`` reads: the URL, the absolute path, the full
            ``data:`` URL text, or the raw bytes.
        declared_ext: Lowercase extension implied by the input (from the URL or
            file name, or the ``data:`` media type), or ``None`` if there is none.
        media_type: The lowercase media type from a ``data:`` URL header (``""``
            if omitted); ``None`` for other source types.
        original: The input as given, before normalisation (used in messages).
    """

    source_type: str
    location: str | None
    value: str | bytes
    declared_ext: str | None
    media_type: str | None = None
    original: str | None = None


@dataclass
class LoadedImage:
    """Bytes read from an ``ImageSource``.

    Attributes:
        data: The image file bytes.
        content_type: The media type reported by the server or ``data:`` URL, or
            guessed from a file's extension; ``""`` if unknown.
        location: Where the bytes actually came from: the final URL after
            redirects, the file path, or ``None``.
    """

    data: bytes
    content_type: str
    location: str | None


# ------------------------------------------------------------- resolving -----

def resolve_source(raw: str | bytes) -> ImageSource:
    """Work out what kind of image source the input is, without checking or reading it.

    Rules, in order:

    * ``bytes`` are raw image data.
    * Text starting with ``data:`` is a ``data:`` URL.
    * Text starting with ``file:`` is a ``file://`` URL for a local file.
    * Text starting with ``//`` or ``<scheme>://`` is a web URL; only http and
      https are accepted.
    * Anything else is a local file path. ``~`` is expanded and relative paths
      are resolved against the current working directory.

    Args:
        raw: A URL, ``data:`` URL, file path or ``file://`` URL, or raw image
            bytes. Text is stripped of whitespace and wrapping quotes.

    Returns:
        The resolved ``ImageSource``.

    Raises:
        ImageError: ``invalid_url`` if the text is empty or is a malformed or
            unsupported URL.
    """
    if isinstance(raw, (bytes, bytearray)):
        return ImageSource("bytes", None, bytes(raw), None)

    text = (raw or "").strip().strip('"\'')
    if not text:
        raise ImageError("invalid_url", "no image source supplied (URL, file path, or payload)")
    lowered = text.lower()

    if lowered.startswith("data:"):
        media_type, _ = parse_data_url_header(text)
        return ImageSource("data", None, text, MEDIA_TYPE_EXT.get(media_type), media_type,
                           original=text[:40])

    if lowered.startswith("file:"):
        return _file_source(file_url_to_path(text), original=text)

    if text.startswith("//") or _URL_SCHEME_RE.match(text):
        url = validate_url(text)
        path = urllib.parse.urlparse(url).path
        return ImageSource("url", url, url, _ext_of(os.path.basename(path)), original=text)

    return _file_source(text, original=text)


def _file_source(path: str, *, original: str) -> ImageSource:
    """Build an ``ImageSource`` for a local path (not yet checked for existence).

    Args:
        path: A file path; ``~`` is expanded and relative paths are made absolute.
        original: The input as given, kept for error messages.

    Returns:
        A ``"file"`` source whose location is the absolute path.
    """
    absolute = os.path.abspath(os.path.expanduser(path))
    return ImageSource("file", absolute, absolute, _ext_of(absolute), original=original)


def _ext_of(name: str) -> str | None:
    """Return a file name's extension, lowercase without the dot, or ``None``."""
    return os.path.splitext(name)[1].lower().lstrip(".") or None


def check_source_policy(source: ImageSource, *, block_local_files: bool) -> None:
    """Refuse a source whose type has been switched off by configuration.

    Args:
        source: The result of ``resolve_source``.
        block_local_files: Refuse local paths and ``file://`` URLs.

    Raises:
        ImageError: ``blocked`` if the source type is switched off.
    """
    if block_local_files and source.source_type == "file":
        raise ImageError(
            "blocked", "local files are blocked (ALT_BLOCK_LOCAL_FILES); pass a URL or image data"
        )


def gate_source(source: ImageSource, allowed_ext: set[str]) -> str:
    """Gate 1: accept or reject a resolved source by its declared type.

    Web URLs and files are judged by their extension (``check_ext``), ``data:``
    URLs by their media type (``check_media_type``). Raw bytes have no declared
    type, so they are always left to the signature check.

    Args:
        source: The result of ``resolve_source``.
        allowed_ext: Accepted extensions, lowercase without dots.

    Returns:
        ``"ok"`` if the declared type is allowed, or ``"unsniffed"`` if the file
        signature check after loading must decide.

    Raises:
        ImageError: ``unsupported_type`` if the extension or media type is rejected.
    """
    if source.source_type == "bytes":
        return "unsniffed"
    if source.source_type == "data":
        return check_media_type(source.media_type or "", allowed_ext)[1]
    return check_ext(source.declared_ext, allowed_ext)[1]


def validate_url(raw: str) -> str:
    """Normalise and check that the input is an absolute http(s) URL.

    Surrounding whitespace and quotes are stripped, and a protocol-relative URL
    (``//host/path``) is upgraded to ``https:``.

    Args:
        raw: The URL string taken from the input.

    Returns:
        The cleaned URL.

    Raises:
        ImageError: ``invalid_url`` if the URL is empty, uses a scheme other
            than http/https, or has no host.
    """
    url = (raw or "").strip().strip('"\'')
    if not url:
        raise ImageError("invalid_url", "no URL supplied (argument, --url, or payload)")
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ImageError(
            "invalid_url",
            f"unsupported scheme '{parsed.scheme or 'none'}' - use http(s), file, data, or a file path",
        )
    if not parsed.netloc:
        raise ImageError("invalid_url", "URL has no host")
    return url


def file_url_to_path(url: str) -> str:
    r"""Convert a ``file:`` URL to a local path.

    Accepts ``file:///abs/path``, ``file://localhost/abs/path`` and
    ``file:/abs/path``. Percent-escapes are decoded, and on Windows
    ``file:///C:/dir/x.jpg`` becomes ``C:\dir\x.jpg``.

    Args:
        url: The ``file:`` URL.

    Returns:
        The local file path.

    Raises:
        ImageError: ``invalid_url`` if the URL names a remote host or has no path.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc not in ("", "localhost"):
        raise ImageError(
            "invalid_url", f"file:// URL names a remote host '{parsed.netloc}'; only local files work"
        )
    if not parsed.path:
        raise ImageError("invalid_url", "file:// URL has no path")
    return urllib.request.url2pathname(parsed.path)


def check_ext(ext: str | None, allowed_ext: set[str]) -> tuple[str | None, str]:
    """Judge a file type from its extension (the core of ``gate_source``).

    Allowed extensions pass. Image types with no decoder installed, image types
    that have a decoder but were left out of the allowlist, and known non-image
    types are rejected before anything is read. Anything else, including no
    extension at all, is left for the file signature check after loading to
    decide. The pipeline also runs this on the format the signature check finds.

    Args:
        ext: The extension, with or without a leading dot, in any case. May be
            empty or ``None``.
        allowed_ext: Accepted extensions, lowercase without dots.

    Returns:
        ``(ext, decision)``: ``ext`` is lowercase without a dot, or ``None`` if
        empty. ``decision`` is ``"ok"`` for an allowed extension or
        ``"unsniffed"`` when the bytes must decide.

    Raises:
        ImageError: ``unsupported_type`` for a rejected extension.
    """
    ext = (ext or "").lower().lstrip(".")
    if ext in allowed_ext:
        return ext, "ok"
    if ext in optional_decoder_exts():
        raise ImageError("unsupported_type", f".{ext} is not in the allowed formats (ALT_ALLOWED_EXT)")
    if ext in UNSUPPORTED_IMAGE_EXT:
        raise ImageError("unsupported_type", f".{ext} rejected - {UNSUPPORTED_IMAGE_EXT[ext]}")
    if ext in NON_IMAGE_EXT:
        raise ImageError("unsupported_type", f"'.{ext}' is not an image file")
    return (ext or None), "unsniffed"


_FORMAT_ALIASES = {"jpeg": {"jpeg", "jpg"}, "jpg": {"jpeg", "jpg"},
                   "tiff": {"tiff", "tif"}, "tif": {"tiff", "tif"}}


def check_detected_format(fmt: str, allowed_ext: set[str]) -> None:
    """Gate 2b: check the format found by the signature check against the allowlist.

    This runs for every source, so a file whose name claims one format but
    whose bytes are another is judged by what it really is. ``jpeg``/``jpg``
    and ``tiff``/``tif`` count as the same format.

    Args:
        fmt: A format name from ``imaging.sniff_image``.
        allowed_ext: Accepted extensions, lowercase without dots.

    Raises:
        ImageError: ``unsupported_type`` if the format isn't allowed, with the
            same advice as ``check_ext`` (e.g. how to enable HEIC).
    """
    if _FORMAT_ALIASES.get(fmt, {fmt}) & allowed_ext:
        return
    check_ext(fmt, allowed_ext)
    raise ImageError("unsupported_type", f"actual format '{fmt}' is not in the allowed formats")


def check_media_type(media_type: str, allowed_ext: set[str]) -> tuple[str | None, str]:
    """Apply the extension gate to a media type such as ``image/png``.

    Args:
        media_type: Lowercase media type from a ``data:`` URL; may be ``""``.
        allowed_ext: Accepted extensions, lowercase without dots.

    Returns:
        The ``(ext, decision)`` tuple from ``check_ext``. An empty or unknown
        ``image/*`` type gives ``(None, "unsniffed")``.

    Raises:
        ImageError: ``unsupported_type`` if the type is not an image, or maps to
            a rejected extension (e.g. ``image/heic``).
    """
    if not media_type:
        return None, "unsniffed"
    if media_type in MEDIA_TYPE_EXT:
        return check_ext(MEDIA_TYPE_EXT[media_type], allowed_ext)
    if not media_type.startswith("image/"):
        raise ImageError("unsupported_type", f"data: URL media type '{media_type}' is not an image")
    return None, "unsniffed"


def parse_data_url_header(url: str) -> tuple[str, bool]:
    """Read the media type and encoding from a ``data:`` URL's header.

    The format is ``data:[<media type>][;<param>...][;base64],<data>``.

    Args:
        url: The full ``data:`` URL.

    Returns:
        ``(media_type, is_base64)``: the lowercase media type (``""`` if
        omitted) and whether the data is base64-encoded.

    Raises:
        ImageError: ``invalid_url`` if there is no comma separating the header
            from the data.
    """
    header, sep, _ = url[5:].partition(",")
    if not sep:
        raise ImageError("invalid_url", "malformed data: URL (no ',' before the data)")
    parts = [p.strip().lower() for p in header.split(";")]
    return parts[0], "base64" in parts[1:]


# --------------------------------------------------------------- loading -----

def load_source(source: ImageSource, max_bytes: int, timeout: float = 60.0, *,
                block_private_urls: bool = False) -> LoadedImage:
    """Read the bytes of a resolved source, enforcing the size cap.

    Args:
        source: The result of ``resolve_source``.
        max_bytes: Largest accepted image, in bytes.
        timeout: Socket timeout in seconds, for web URLs only.
        block_private_urls: Refuse to download from non-public addresses (see
            ``network``). Web URLs only.

    Returns:
        The ``LoadedImage``.

    Raises:
        ImageError: Any error from ``fetch_image``, ``read_file`` or
            ``decode_data_url``; for raw bytes, ``too_large`` or ``invalid_url``
            (empty input).
    """
    if source.source_type == "url":
        data, ctype, final_url = fetch_image(
            source.value, max_bytes, timeout, block_private=block_private_urls
        )
        return LoadedImage(data, ctype, final_url)
    if source.source_type == "file":
        data, ctype = read_file(source.value, max_bytes, original=source.original)
        return LoadedImage(data, ctype, source.location)
    if source.source_type == "data":
        data, ctype = decode_data_url(source.value, max_bytes)
        return LoadedImage(data, ctype, None)

    data = source.value
    if not data:
        raise ImageError("invalid_url", "no image bytes received")
    if len(data) > max_bytes:
        raise _too_large(max_bytes, "use a smaller image")
    return LoadedImage(data, "", None)


def _too_large(max_bytes: int, tip: str) -> ImageError:
    """Build the ``too_large`` error for a cap of ``max_bytes``.

    Args:
        max_bytes: The cap that was exceeded.
        tip: Source-specific advice appended to the message.

    Returns:
        The error, ready to raise.
    """
    return ImageError(
        "too_large",
        f"image exceeds {max_bytes / (1024 * 1024):g}MB cap - raise --max-mb/ALT_MAX_MB or {tip}",
    )


def fetch_image(url: str, max_bytes: int, timeout: float = 60.0, *,
                block_private: bool = False) -> tuple[bytes, str, str]:
    """Download the image into memory, enforcing a size cap. Nothing touches disk.

    Redirects are followed, but only to other http(s) URLs. A non-image
    Content-Type only logs a warning, because the byte signature check that
    follows is what decides.

    Args:
        url: A validated http(s) URL.
        max_bytes: Abort once the body grows past this many bytes.
        timeout: Socket timeout in seconds for connecting and each read.
        block_private: Refuse to connect to non-public addresses, including
            after a redirect (see ``network.build_opener``).

    Returns:
        ``(data, content_type, final_url)``: the body bytes, the response
        Content-Type header (``""`` if absent), and the URL after redirects.

    Raises:
        ImageError: ``too_large`` if the body exceeds ``max_bytes``;
            ``download_failed`` on an HTTP error status, a connection failure,
            a timeout, or an empty body; ``blocked`` if ``block_private`` is set
            and the URL (or a redirect) leads to a non-public address, or a
            redirect leads to a non-http(s) URL.
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"alt-text-generator/{__version__}", "Accept": "image/*,*/*;q=0.8"},
    )
    chunks, total = [], 0
    try:
        with build_opener(block_private=block_private).open(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "") or ""
            final_url = resp.geturl()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise _too_large(max_bytes, "pass a smaller/thumbnail URL")
                chunks.append(chunk)
    except urllib.error.HTTPError as exc:
        raise ImageError("download_failed", f"HTTP {exc.code} fetching image - {exc.reason}") from None
    except urllib.error.URLError as exc:
        raise ImageError("download_failed", f"cannot reach host - {exc.reason}") from None
    except TimeoutError:
        raise ImageError("download_failed", "timed out downloading image") from None

    data = b"".join(chunks)
    if not data:
        raise ImageError("download_failed", "server returned 0 bytes")
    if not ctype.startswith("image"):
        log(f"warning: Content-Type is '{ctype or 'none'}' - verifying bytes instead")
    return data, ctype, final_url


def read_file(path: str, max_bytes: int, *, original: str | None = None) -> tuple[bytes, str]:
    """Read a local image file into memory, enforcing a size cap.

    Only regular files are read, so directories, devices and pipes are refused.
    The size is checked before reading, and the read itself stops one byte past
    the cap, in case the file grows in the meantime.

    Args:
        path: Absolute path to the file.
        max_bytes: Largest accepted file, in bytes.
        original: The path as the user gave it. If it looks like a web address
            missing its ``https://``, the not-found message says so.

    Returns:
        ``(data, content_type)``: the file bytes and the media type guessed from
        the extension (``""`` if unknown).

    Raises:
        ImageError: ``file_not_found`` if nothing exists at the path;
            ``file_unreadable`` if it is not a regular file, is empty, or can't
            be read (e.g. permissions); ``too_large`` if it exceeds the cap.
    """
    try:
        info = os.stat(path)
    except FileNotFoundError:
        hint = ""
        if original and _LOOKS_LIKE_DOMAIN_RE.match(original):
            hint = " - if this is a web address, include https://"
        raise ImageError("file_not_found", f"no such file: {path}{hint}") from None
    except OSError as exc:
        raise ImageError("file_unreadable", f"cannot access {path} - {exc.strerror}") from None

    if stat.S_ISDIR(info.st_mode):
        raise ImageError("file_unreadable", f"{path} is a directory, not an image file")
    if not stat.S_ISREG(info.st_mode):
        raise ImageError("file_unreadable", f"{path} is not a regular file")
    if info.st_size > max_bytes:
        raise _too_large(max_bytes, "use a smaller image")

    try:
        with open(path, "rb") as fh:
            data = fh.read(max_bytes + 1)
    except OSError as exc:
        raise ImageError("file_unreadable", f"cannot read {path} - {exc.strerror}") from None

    if len(data) > max_bytes:
        raise _too_large(max_bytes, "use a smaller image")
    if not data:
        raise ImageError("file_unreadable", f"{path} is empty")
    return data, mimetypes.guess_type(path)[0] or ""


def decode_data_url(url: str, max_bytes: int) -> tuple[bytes, str]:
    """Decode the image bytes embedded in a ``data:`` URL.

    Base64 data may contain whitespace or line breaks, may be missing its
    ``=`` padding, and may use the URL-safe alphabet (``-`` and ``_``). Data
    that isn't base64 is percent-decoded. The size cap is checked on the
    estimated decoded size before decoding, and again after.

    Args:
        url: The full ``data:`` URL.
        max_bytes: Largest accepted decoded image, in bytes.

    Returns:
        ``(data, media_type)``: the decoded bytes and the lowercase media type
        from the header (``""`` if omitted).

    Raises:
        ImageError: ``invalid_url`` if the URL is malformed, the base64 is
            invalid, or there is no data; ``too_large`` if it exceeds the cap.
    """
    media_type, is_base64 = parse_data_url_header(url)
    payload = url.partition(",")[2]

    if is_base64:
        if "%" in payload:
            payload = urllib.parse.unquote(payload)
        payload = re.sub(r"\s+", "", payload)
        if len(payload) * 3 // 4 > max_bytes:
            raise _too_large(max_bytes, "use a smaller image")
        payload += "=" * (-len(payload) % 4)
        try:
            altchars = b"-_" if ("-" in payload or "_" in payload) else None
            data = base64.b64decode(payload, altchars=altchars, validate=True)
        except (binascii.Error, ValueError):
            raise ImageError("invalid_url", "data: URL contains invalid base64") from None
    else:
        data = urllib.parse.unquote_to_bytes(payload)

    if len(data) > max_bytes:
        raise _too_large(max_bytes, "use a smaller image")
    if not data:
        raise ImageError("invalid_url", "data: URL contains no data")
    return data, media_type
