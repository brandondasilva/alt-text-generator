"""Confirming image bytes by signature, and downscaling them for the model."""

from __future__ import annotations

import io

from .errors import ImageError

try:
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 80_000_000
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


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
