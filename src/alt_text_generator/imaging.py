"""Confirming image bytes by signature, and downscaling them for the model.

Pillow is optional at import time: if it is missing, ``prepare_image`` reports a
``missing_dependency`` error instead of this module failing to import.

Two optional decoders are picked up automatically when present:

* ``pillow-heif`` (``pip install 'alt-text-generator[heif]'``) adds HEIC/HEIF,
  the default format for iPhone photos.
* AVIF is decoded by Pillow itself when it was built with AVIF support, which
  recent Pillow wheels are.

Attributes:
    SIGNATURES: ``(magic bytes prefix, format name)`` pairs checked in order.
    HEIF_BRANDS: ISO-BMFF ``ftyp`` brands that mean HEIC/HEIF.
    AVIF_BRANDS: ISO-BMFF ``ftyp`` brands that mean AVIF.
"""

from __future__ import annotations

import io

from .errors import ImageError

try:
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 80_000_000
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    _HAS_HEIF = True
except Exception:  # noqa: BLE001 - not installed, or no Pillow for it to register with
    _HAS_HEIF = False

try:
    from PIL import features as _pil_features

    _HAS_AVIF = bool(_pil_features.check("avif"))
except Exception:  # noqa: BLE001 - older Pillow without the AVIF feature flag
    _HAS_AVIF = False

HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"}
AVIF_BRANDS = {b"avif", b"avis"}


def optional_decoder_exts() -> set[str]:
    """Return the extra formats that installed optional decoders can read.

    Returns:
        A subset of ``{"heic", "heif", "avif"}``; empty if no optional decoder
        is available.
    """
    exts = set()
    if _HAS_HEIF:
        exts |= {"heic", "heif"}
    if _HAS_AVIF:
        exts.add("avif")
    return exts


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
    """Gate 2: identify the real file type from its leading "magic" bytes.

    Catches HTML error pages, videos and PDFs passed off as images, whether
    downloaded, read from a file, or decoded from a ``data:`` URL.

    HEIC and AVIF share their container format (ISO-BMFF) with MP4 and MOV
    video, so they are told apart by the "brand" that follows ``ftyp``.

    Args:
        head: The first bytes of the file (16 is enough for every check).

    Returns:
        ``"jpeg"``, ``"png"``, ``"gif"``, ``"bmp"``, ``"tiff"``, ``"webp"``,
        ``"heic"``, ``"heif"`` or ``"avif"``, or ``None`` if the bytes match no
        known image signature. Whether that format is accepted is decided
        separately, by the allowlist.

    Raises:
        ImageError: ``unsupported_type`` if the bytes are a video container
            (MP4/MOV) or a PDF.
    """
    for sig, kind in SIGNATURES:
        if head.startswith(sig):
            return kind
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in AVIF_BRANDS:
            return "avif"
        if brand in HEIF_BRANDS:
            return "heif" if brand in (b"mif1", b"msf1") else "heic"
        raise ImageError("unsupported_type", "source is a video container (MP4/MOV), not an image")
    if head[:4] == b"%PDF":
        raise ImageError("unsupported_type", "source is a PDF, not an image")
    return None


def prepare_image(raw: bytes, max_edge: int) -> tuple[bytes, dict]:
    """Decode, orient and downscale an image, then re-encode it as JPEG for the model.

    Steps: apply the EXIF orientation (so phone photos aren't sideways), shrink
    so the longest edge is at most ``max_edge`` (never enlarging), flatten any
    transparency onto white, and save as an RGB JPEG at quality 85.

    Args:
        raw: The original image file bytes.
        max_edge: Maximum length in pixels of the longer side.

    Returns:
        ``(jpeg_bytes, meta)``. ``meta`` holds ``source_format``,
        ``source_width``, ``source_height``, the output ``width`` and ``height``,
        ``bytes`` (output size), ``resized`` and ``scale``.

    Raises:
        ImageError: ``missing_dependency`` if Pillow isn't installed;
            ``not_an_image`` if Pillow can't decode the bytes.
    """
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
            "not_an_image", f"could not decode image data - {type(exc).__name__}: {exc}"
        ) from None
