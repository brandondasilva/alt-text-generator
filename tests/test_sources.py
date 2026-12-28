"""Tests for URL validation, the extension gate and downloading (``sources`` module)."""

import pytest

from alt_text_generator.errors import ImageError
from alt_text_generator.sources import check_extension, fetch_image, validate_url


class TestValidateUrl:
    """``validate_url``: which inputs count as a usable image URL."""

    def test_accepts_http_and_https(self):
        """Absolute http and https URLs pass unchanged."""
        assert validate_url("https://x.test/a.jpg") == "https://x.test/a.jpg"
        assert validate_url("http://x.test/a.jpg") == "http://x.test/a.jpg"

    def test_protocol_relative_becomes_https(self):
        """``//host/path`` is upgraded to https."""
        assert validate_url("//x.test/a.jpg") == "https://x.test/a.jpg"

    @pytest.mark.parametrize("raw, msg", [
        ("", "no URL supplied"),
        ("data:image/png;base64,AAAA", "data: URLs are not supported"),
        ("ftp://x.test/a.jpg", "unsupported scheme 'ftp'"),
        ("/home/me/a.jpg", "unsupported scheme 'none'"),
        ("https:///a.jpg", "URL has no host"),
    ])
    def test_rejects(self, raw, msg):
        """Empty, ``data:``, non-http schemes, bare paths and hostless URLs fail."""
        with pytest.raises(ImageError, match=msg) as e:
            validate_url(raw)
        assert e.value.code == "invalid_url"


class TestCheckExtension:
    """``check_extension``: the pre-download file-type gate."""

    def test_allowed(self):
        """An allowed extension passes, case-insensitively, ignoring the query."""
        assert check_extension("https://x.test/A.JPG?x=1") == ("jpg", "ok")

    def test_no_extension_is_unsniffed(self):
        """A path with no extension is left for the byte check."""
        assert check_extension("https://x.test/media/123") == (None, "unsniffed")

    def test_unknown_extension_is_unsniffed(self):
        """An unrecognised extension is left for the byte check."""
        assert check_extension("https://x.test/a.php") == ("php", "unsniffed")

    @pytest.mark.parametrize("ext", ["heic", "avif", "svg", "ico"])
    def test_known_unsupported_image(self, ext):
        """HEIC, AVIF, SVG and ICO are rejected before downloading."""
        with pytest.raises(ImageError, match="rejected") as e:
            check_extension(f"https://x.test/a.{ext}")
        assert e.value.code == "unsupported_type"

    @pytest.mark.parametrize("ext", ["mp4", "pdf", "html"])
    def test_non_image(self, ext):
        """Video, document and web-page extensions are rejected."""
        with pytest.raises(ImageError, match="is not an image file"):
            check_extension(f"https://x.test/a.{ext}")


class TestFetchImage:
    """``fetch_image`` against the local fake server."""

    def test_downloads(self, server):
        """Returns the bytes, Content-Type and final URL."""
        data, ctype, final = fetch_image(server.url("/photo.jpg"), 10 * 1024 * 1024)
        assert data[:3] == b"\xff\xd8\xff"
        assert ctype == "image/jpeg"
        assert final == server.url("/photo.jpg")

    def test_size_cap(self, server):
        """A body over ``max_bytes`` is ``too_large``."""
        with pytest.raises(ImageError) as e:
            fetch_image(server.url("/photo.jpg"), 100)
        assert e.value.code == "too_large"

    def test_http_error(self, server):
        """An HTTP error status is ``download_failed`` with the code."""
        with pytest.raises(ImageError, match="HTTP 404") as e:
            fetch_image(server.url("/missing.jpg"), 1024)
        assert e.value.code == "download_failed"

    def test_empty_body(self, server):
        """A zero-byte response is ``download_failed``."""
        with pytest.raises(ImageError, match="0 bytes"):
            fetch_image(server.url("/empty.jpg"), 1024)

    def test_unreachable(self):
        """A refused connection is ``download_failed``."""
        with pytest.raises(ImageError, match="cannot reach host") as e:
            fetch_image("http://127.0.0.1:9/a.jpg", 1024, timeout=2)
        assert e.value.code == "download_failed"
