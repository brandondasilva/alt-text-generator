import pytest

from alt_text_generator.errors import ImageError
from alt_text_generator.sources import check_extension, fetch_image, validate_url


class TestValidateUrl:
    def test_accepts_http_and_https(self):
        assert validate_url("https://x.test/a.jpg") == "https://x.test/a.jpg"
        assert validate_url("http://x.test/a.jpg") == "http://x.test/a.jpg"

    def test_protocol_relative_becomes_https(self):
        assert validate_url("//x.test/a.jpg") == "https://x.test/a.jpg"

    @pytest.mark.parametrize("raw, msg", [
        ("", "no URL supplied"),
        ("data:image/png;base64,AAAA", "data: URLs are not supported"),
        ("ftp://x.test/a.jpg", "unsupported scheme 'ftp'"),
        ("/home/me/a.jpg", "unsupported scheme 'none'"),
        ("https:///a.jpg", "URL has no host"),
    ])
    def test_rejects(self, raw, msg):
        with pytest.raises(ImageError, match=msg) as e:
            validate_url(raw)
        assert e.value.code == "invalid_url"


class TestCheckExtension:
    def test_allowed(self):
        assert check_extension("https://x.test/A.JPG?x=1") == ("jpg", "ok")

    def test_no_extension_is_unsniffed(self):
        assert check_extension("https://x.test/media/123") == (None, "unsniffed")

    def test_unknown_extension_is_unsniffed(self):
        assert check_extension("https://x.test/a.php") == ("php", "unsniffed")

    @pytest.mark.parametrize("ext", ["heic", "avif", "svg", "ico"])
    def test_known_unsupported_image(self, ext):
        with pytest.raises(ImageError, match="rejected") as e:
            check_extension(f"https://x.test/a.{ext}")
        assert e.value.code == "unsupported_type"

    @pytest.mark.parametrize("ext", ["mp4", "pdf", "html"])
    def test_non_image(self, ext):
        with pytest.raises(ImageError, match="is not an image file"):
            check_extension(f"https://x.test/a.{ext}")


class TestFetchImage:
    def test_downloads(self, server):
        data, ctype, final = fetch_image(server.url("/photo.jpg"), 10 * 1024 * 1024)
        assert data[:3] == b"\xff\xd8\xff"
        assert ctype == "image/jpeg"
        assert final == server.url("/photo.jpg")

    def test_size_cap(self, server):
        with pytest.raises(ImageError) as e:
            fetch_image(server.url("/photo.jpg"), 100)
        assert e.value.code == "too_large"

    def test_http_error(self, server):
        with pytest.raises(ImageError, match="HTTP 404") as e:
            fetch_image(server.url("/missing.jpg"), 1024)
        assert e.value.code == "download_failed"

    def test_empty_body(self, server):
        with pytest.raises(ImageError, match="0 bytes"):
            fetch_image(server.url("/empty.jpg"), 1024)

    def test_unreachable(self):
        with pytest.raises(ImageError, match="cannot reach host") as e:
            fetch_image("http://127.0.0.1:9/a.jpg", 1024, timeout=2)
        assert e.value.code == "download_failed"
