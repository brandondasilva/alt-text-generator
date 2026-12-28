"""Tests for signature sniffing and resizing (``imaging`` module)."""

import io

import pytest
from PIL import Image

from alt_text_generator import imaging
from alt_text_generator.errors import ImageError
from alt_text_generator.imaging import optional_decoder_exts, prepare_image, sniff_image
from conftest import make_image

HAS_HEIF = "heic" in optional_decoder_exts()
HAS_AVIF = "avif" in optional_decoder_exts()


class TestSniff:
    """``sniff_image``: recognising real file types from leading bytes."""

    @pytest.mark.parametrize("fmt, kind", [
        ("JPEG", "jpeg"), ("PNG", "png"), ("GIF", "gif"),
        ("BMP", "bmp"), ("TIFF", "tiff"), ("WEBP", "webp"),
    ])
    def test_real_images(self, fmt, kind):
        """Each supported format is identified from bytes Pillow wrote."""
        assert sniff_image(make_image(fmt)[:16]) == kind

    def test_html_is_unknown(self):
        """An HTML page returns ``None`` (not an image)."""
        assert sniff_image(b"<!DOCTYPE html>") is None

    @pytest.mark.parametrize("brand, kind", [
        (b"heic", "heic"), (b"heix", "heic"), (b"mif1", "heif"), (b"avif", "avif"), (b"avis", "avif"),
    ])
    def test_heif_and_avif_brands(self, brand, kind):
        """HEIC/HEIF and AVIF are told apart from video by their ``ftyp`` brand."""
        assert sniff_image(b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00") == kind

    def test_video_container(self):
        """MP4/MOV bytes raise ``unsupported_type``."""
        with pytest.raises(ImageError, match="video container") as e:
            sniff_image(b"\x00\x00\x00\x18ftypmp42")
        assert e.value.code == "unsupported_type"

    def test_pdf(self):
        """PDF bytes raise ``unsupported_type``."""
        with pytest.raises(ImageError, match="PDF"):
            sniff_image(b"%PDF-1.7\n")


def decode(data: bytes) -> Image.Image:
    """Open encoded image bytes with Pillow."""
    return Image.open(io.BytesIO(data))


class TestPrepareImage:
    """``prepare_image``: orientation, resizing and re-encoding."""

    def test_downscales_long_edge(self):
        """The longer side is shrunk to ``max_edge``, keeping the aspect ratio."""
        out, meta = prepare_image(make_image("PNG", (2000, 1000)), 1000)
        assert decode(out).size == (1000, 500)
        assert meta["resized"] is True
        assert meta["scale"] == 0.5
        assert (meta["source_width"], meta["source_height"]) == (2000, 1000)
        assert meta["source_format"] == "PNG"

    def test_never_upscales(self):
        """Images already within ``max_edge`` keep their size."""
        out, meta = prepare_image(make_image("PNG", (100, 50)), 1000)
        assert decode(out).size == (100, 50)
        assert meta["resized"] is False
        assert meta["scale"] == 1.0

    def test_output_is_rgb_jpeg(self):
        """Output is always an RGB JPEG, and ``meta['bytes']`` matches its size."""
        out, meta = prepare_image(make_image("PNG", mode="RGBA"), 512)
        img = decode(out)
        assert img.format == "JPEG"
        assert img.mode == "RGB"
        assert meta["bytes"] == len(out)

    def test_transparency_flattened_on_white(self):
        """50% transparent black becomes mid-grey on a white background."""
        out, _ = prepare_image(make_image("PNG", (8, 8), mode="RGBA", color=(0, 0, 0)), 512)
        r, g, b = decode(out).getpixel((4, 4))
        assert 110 < r < 145 and 110 < g < 145 and 110 < b < 145  # 50% black over white

    def test_exif_orientation_applied(self):
        """An EXIF rotate-90 tag swaps width and height in the output."""
        img = Image.new("RGB", (40, 20))
        exif = img.getexif()
        exif[0x0112] = 6  # rotate 90° CW on display
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        out, _ = prepare_image(buf.getvalue(), 512)
        assert decode(out).size == (20, 40)

    def test_garbage_bytes(self):
        """Bytes with a JPEG header but no real image are ``not_an_image``."""
        with pytest.raises(ImageError) as e:
            prepare_image(b"\xff\xd8\xffnot really a jpeg", 512)
        assert e.value.code == "not_an_image"


class TestOptionalDecoders:
    """HEIC/HEIF (pillow-heif) and AVIF (Pillow) support, when installed."""

    def test_reported_formats_follow_flags(self, monkeypatch):
        """``optional_decoder_exts`` reflects which decoders loaded."""
        monkeypatch.setattr(imaging, "_HAS_HEIF", True)
        monkeypatch.setattr(imaging, "_HAS_AVIF", False)
        assert optional_decoder_exts() == {"heic", "heif"}
        monkeypatch.setattr(imaging, "_HAS_HEIF", False)
        assert optional_decoder_exts() == set()

    @pytest.mark.skipif(not HAS_HEIF, reason="pillow-heif not installed")
    def test_heic_decodes(self):
        """A real HEIC file is sniffed and resized like any other image."""
        data = make_image("HEIF", (300, 200))
        assert sniff_image(data[:16]) == "heic"
        out, meta = prepare_image(data, 150)
        assert decode(out).size == (150, 100)
        assert meta["source_format"] == "HEIF"

    @pytest.mark.skipif(not HAS_AVIF, reason="Pillow built without AVIF")
    def test_avif_decodes(self):
        """A real AVIF file is sniffed and resized like any other image."""
        data = make_image("AVIF", (300, 200))
        assert sniff_image(data[:16]) == "avif"
        out, meta = prepare_image(data, 150)
        assert decode(out).size == (150, 100)
        assert meta["source_format"] == "AVIF"
