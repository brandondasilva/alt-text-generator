import io

import pytest
from PIL import Image

from alt_text_generator.errors import ImageError
from alt_text_generator.imaging import prepare_image, sniff_image
from conftest import make_image


class TestSniff:
    @pytest.mark.parametrize("fmt, kind", [
        ("JPEG", "jpeg"), ("PNG", "png"), ("GIF", "gif"),
        ("BMP", "bmp"), ("TIFF", "tiff"), ("WEBP", "webp"),
    ])
    def test_real_images(self, fmt, kind):
        assert sniff_image(make_image(fmt)[:16]) == kind

    def test_html_is_unknown(self):
        assert sniff_image(b"<!DOCTYPE html>") is None

    def test_video_container(self):
        with pytest.raises(ImageError, match="video container") as e:
            sniff_image(b"\x00\x00\x00\x18ftypmp42")
        assert e.value.code == "unsupported_type"

    def test_pdf(self):
        with pytest.raises(ImageError, match="PDF"):
            sniff_image(b"%PDF-1.7\n")


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


class TestPrepareImage:
    def test_downscales_long_edge(self):
        out, meta = prepare_image(make_image("PNG", (2000, 1000)), 1000)
        assert decode(out).size == (1000, 500)
        assert meta["resized"] is True
        assert meta["scale"] == 0.5
        assert (meta["source_width"], meta["source_height"]) == (2000, 1000)
        assert meta["source_format"] == "PNG"

    def test_never_upscales(self):
        out, meta = prepare_image(make_image("PNG", (100, 50)), 1000)
        assert decode(out).size == (100, 50)
        assert meta["resized"] is False
        assert meta["scale"] == 1.0

    def test_output_is_rgb_jpeg(self):
        out, meta = prepare_image(make_image("PNG", mode="RGBA"), 512)
        img = decode(out)
        assert img.format == "JPEG"
        assert img.mode == "RGB"
        assert meta["bytes"] == len(out)

    def test_transparency_flattened_on_white(self):
        out, _ = prepare_image(make_image("PNG", (8, 8), mode="RGBA", color=(0, 0, 0)), 512)
        r, g, b = decode(out).getpixel((4, 4))
        assert 110 < r < 145 and 110 < g < 145 and 110 < b < 145  # 50% black over white

    def test_exif_orientation_applied(self):
        img = Image.new("RGB", (40, 20))
        exif = img.getexif()
        exif[0x0112] = 6  # rotate 90° CW on display
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        out, _ = prepare_image(buf.getvalue(), 512)
        assert decode(out).size == (20, 40)

    def test_garbage_bytes(self):
        with pytest.raises(ImageError) as e:
            prepare_image(b"\xff\xd8\xffnot really a jpeg", 512)
        assert e.value.code == "not_an_image"
