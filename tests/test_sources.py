"""Tests for resolving and loading every kind of image source (``sources`` module)."""

import base64
import os
import urllib.parse

import pytest

from alt_text_generator import sources
from alt_text_generator.config import BASE_ALLOWED_EXT
from alt_text_generator.errors import ImageError
from alt_text_generator.sources import (
    check_detected_format,
    check_ext,
    check_media_type,
    check_source_policy,
    decode_data_url,
    fetch_image,
    gate_source,
    load_source,
    read_file,
    resolve_source,
    validate_url,
)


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
        ("data:image/png;base64,AAAA", "unsupported scheme 'data'"),
        ("ftp://x.test/a.jpg", "unsupported scheme 'ftp'"),
        ("/home/me/a.jpg", "unsupported scheme 'none'"),
        ("https:///a.jpg", "URL has no host"),
    ])
    def test_rejects(self, raw, msg):
        """Empty, non-http schemes, bare paths and hostless URLs fail.

        (``resolve_source`` routes ``data:`` URLs and paths elsewhere before this
        is called; ``validate_url`` itself only accepts http and https.)
        """
        with pytest.raises(ImageError, match=msg) as e:
            validate_url(raw)
        assert e.value.code == "invalid_url"


BASE = set(BASE_ALLOWED_EXT)


def gate(raw, allowed=BASE):
    """Resolve ``raw`` and return the gate's decision for the ``allowed`` formats."""
    return gate_source(resolve_source(raw), allowed)


class TestGateUrl:
    """``gate_source`` on web URLs: the pre-download file-type gate."""

    def test_allowed(self):
        """An allowed extension passes, case-insensitively, ignoring the query."""
        assert gate("https://x.test/A.JPG?x=1") == "ok"

    def test_no_extension_is_unsniffed(self):
        """A path with no extension is left for the byte check."""
        assert gate("https://x.test/media/123") == "unsniffed"

    def test_unknown_extension_is_unsniffed(self):
        """An unrecognised extension is left for the byte check."""
        assert gate("https://x.test/a.php") == "unsniffed"

    @pytest.mark.parametrize("ext", ["svg", "ico"])
    def test_known_unsupported_image(self, ext):
        """SVG and ICO are rejected before downloading."""
        with pytest.raises(ImageError, match="rejected") as e:
            gate(f"https://x.test/a.{ext}")
        assert e.value.code == "unsupported_type"

    @pytest.mark.parametrize("ext", ["mp4", "pdf", "html"])
    def test_non_image(self, ext):
        """Video, document and web-page extensions are rejected."""
        with pytest.raises(ImageError, match="is not an image file"):
            gate(f"https://x.test/a.{ext}")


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


def data_url(data: bytes, media_type: str = "image/png") -> str:
    """Encode ``data`` as a base64 ``data:`` URL."""
    return f"data:{media_type};base64," + base64.b64encode(data).decode()


class TestResolveSource:
    """``resolve_source``: deciding what kind of source the input is."""

    def test_http_url(self):
        """Web URLs are normalised; the extension comes from the path, not the query."""
        src = resolve_source(" 'https://x.test/a.png?sig=1' ")
        assert (src.source_type, src.location, src.declared_ext) == (
            "url", "https://x.test/a.png?sig=1", "png")

    def test_protocol_relative_url(self):
        """``//host/path`` is a web URL, upgraded to https."""
        assert resolve_source("//x.test/a.jpg").location == "https://x.test/a.jpg"

    @pytest.mark.parametrize("raw", ["ftp://x.test/a.jpg", "s3://bucket/a.jpg"])
    def test_other_schemes_rejected(self, raw):
        """Any ``scheme://`` other than http(s) and file is ``invalid_url``."""
        with pytest.raises(ImageError, match="unsupported scheme") as e:
            resolve_source(raw)
        assert e.value.code == "invalid_url"

    def test_absolute_path(self, tmp_path):
        """An absolute path is a file source located at that path."""
        path = tmp_path / "photo.JPG"
        src = resolve_source(str(path))
        assert (src.source_type, src.location, src.declared_ext) == ("file", str(path), "jpg")

    def test_relative_path_resolved_against_cwd(self, tmp_path, monkeypatch):
        """A relative path becomes absolute, relative to the working directory."""
        monkeypatch.chdir(tmp_path)
        assert resolve_source("pics/a.png").location == str(tmp_path / "pics" / "a.png")

    def test_home_expanded(self, tmp_path, monkeypatch):
        """``~`` expands to the home directory."""
        monkeypatch.setenv("HOME", str(tmp_path))
        assert resolve_source("~/a.png").location == str(tmp_path / "a.png")

    def test_path_without_extension_is_unsniffed(self, tmp_path):
        """A file with no extension is left for the signature check."""
        assert gate(str(tmp_path / "IMG0001")) == "unsniffed"

    @pytest.mark.parametrize("name", ["clip.mp4", "photo.heic", "notes.txt"])
    def test_path_extension_gate(self, tmp_path, name):
        """Rejected extensions fail at the gate, before the file is read (it needn't exist)."""
        assert resolve_source(str(tmp_path / name)).source_type == "file"
        with pytest.raises(ImageError) as e:
            gate(str(tmp_path / name))
        assert e.value.code == "unsupported_type"

    @pytest.mark.parametrize("prefix", ["file://", "file://localhost", "file:", "FILE://"])
    def test_file_urls(self, tmp_path, prefix):
        """``file:`` URL spellings all resolve to the same local path."""
        path = tmp_path / "a b.png"
        url = prefix + urllib.parse.quote(str(path))
        src = resolve_source(url)
        assert (src.source_type, src.location) == ("file", str(path))

    def test_file_url_remote_host(self):
        """A ``file://`` URL naming another host is refused."""
        with pytest.raises(ImageError, match="remote host") as e:
            resolve_source("file://server/share/a.jpg")
        assert e.value.code == "invalid_url"

    def test_data_url(self):
        """A ``data:`` URL takes its extension from the media type and reports no location."""
        src = resolve_source("data:image/webp;base64,AAAA")
        assert (src.source_type, src.location, src.declared_ext, src.media_type) == (
            "data", None, "webp", "image/webp")
        assert gate_source(src, BASE) == "ok"

    def test_data_url_non_image_rejected_at_gate(self):
        """A ``data:`` URL with a non-image media type is rejected by the gate."""
        with pytest.raises(ImageError, match="text/html") as e:
            gate("data:text/html,<p>hi</p>")
        assert e.value.code == "unsupported_type"

    def test_bytes(self):
        """Raw bytes are a ``bytes`` source, always checked by signature."""
        src = resolve_source(b"\xff\xd8\xff")
        assert (src.source_type, src.location, src.value) == ("bytes", None, b"\xff\xd8\xff")
        assert gate_source(src, BASE) == "unsniffed"

    def test_empty(self):
        """Empty or whitespace-only text is ``invalid_url``."""
        with pytest.raises(ImageError) as e:
            resolve_source("  ")
        assert e.value.code == "invalid_url"


class TestCheckMediaType:
    """``check_media_type``: the extension gate applied to ``data:`` media types."""

    @pytest.mark.parametrize("media_type, ext", [
        ("image/jpeg", "jpg"), ("image/png", "png"), ("image/x-ms-bmp", "bmp"),
    ])
    def test_known_types(self, media_type, ext):
        """Known image types map to their extension and pass."""
        assert check_media_type(media_type, BASE) == (ext, "ok")

    @pytest.mark.parametrize("media_type", ["", "image/x-unknown"])
    def test_unknown_left_to_signature(self, media_type):
        """No type, or an unknown ``image/*`` type, is left for the signature check."""
        assert check_media_type(media_type, BASE) == (None, "unsniffed")

    @pytest.mark.parametrize("media_type", ["text/html", "application/pdf", "image/heic", "image/svg+xml"])
    def test_rejected(self, media_type):
        """Non-image types and unsupported image types are rejected."""
        with pytest.raises(ImageError) as e:
            check_media_type(media_type, BASE)
        assert e.value.code == "unsupported_type"


class TestDecodeDataUrl:
    """``decode_data_url``: getting image bytes out of a ``data:`` URL."""

    def test_base64(self, jpeg_bytes):
        """Standard base64 decodes to the original bytes and media type."""
        assert decode_data_url(data_url(jpeg_bytes, "image/jpeg"), 10**6) == (jpeg_bytes, "image/jpeg")

    def test_tolerates_whitespace_missing_padding_and_urlsafe(self):
        """Line breaks, absent ``=`` padding and the URL-safe alphabet are all accepted."""
        raw = b"\xfb\xff\xbf\x00"                       # encodes with '+' / '/' and needs padding
        std = base64.b64encode(raw).decode()
        assert decode_data_url("data:;base64," + std[:3] + "\n" + std[3:].rstrip("="), 99)[0] == raw
        safe = base64.urlsafe_b64encode(raw).decode()
        assert decode_data_url("data:image/png;base64," + safe, 99)[0] == raw

    def test_percent_encoded(self):
        """Data without ``;base64`` is percent-decoded."""
        assert decode_data_url("data:image/bmp,BM%00%01", 99) == (b"BM\x00\x01", "image/bmp")

    def test_media_type_params_and_case(self):
        """Extra parameters are ignored and the media type is lowercased."""
        _, media_type = decode_data_url("data:Image/PNG;charset=x;BASE64,AAAA", 99)
        assert media_type == "image/png"

    @pytest.mark.parametrize("url, msg", [
        ("data:image/png;base64", "no ','"),
        ("data:image/png;base64,@@@@", "invalid base64"),
        ("data:image/png;base64,", "no data"),
    ])
    def test_malformed(self, url, msg):
        """A missing comma, bad base64 or empty data is ``invalid_url``."""
        with pytest.raises(ImageError, match=msg) as e:
            decode_data_url(url, 99)
        assert e.value.code == "invalid_url"

    def test_size_cap_checked_before_decoding(self):
        """An over-cap payload is refused from its length alone."""
        with pytest.raises(ImageError) as e:
            decode_data_url("data:image/png;base64," + "A" * 4000, 1000)
        assert e.value.code == "too_large"


class TestReadFile:
    """``read_file``: reading local image files safely."""

    def test_reads_and_guesses_type(self, tmp_path, jpeg_bytes):
        """Returns the bytes and a media type guessed from the extension."""
        path = tmp_path / "a.jpg"
        path.write_bytes(jpeg_bytes)
        assert read_file(str(path), 10**6) == (jpeg_bytes, "image/jpeg")

    def test_unknown_extension_has_no_type(self, tmp_path):
        """A file with no extension gets an empty media type."""
        path = tmp_path / "IMG0001"
        path.write_bytes(b"\xff\xd8\xff")
        assert read_file(str(path), 99)[1] == ""

    def test_missing(self, tmp_path):
        """A path that doesn't exist is ``file_not_found``."""
        with pytest.raises(ImageError, match="no such file") as e:
            read_file(str(tmp_path / "nope.jpg"), 99)
        assert e.value.code == "file_not_found"

    def test_missing_web_address_hint(self, tmp_path):
        """A missing path that looks like a domain suggests adding https://."""
        with pytest.raises(ImageError, match="include https://"):
            read_file(str(tmp_path / "example.com/a.jpg"), 99, original="example.com/a.jpg")

    def test_directory(self, tmp_path):
        """A directory is ``file_unreadable``."""
        with pytest.raises(ImageError, match="is a directory") as e:
            read_file(str(tmp_path), 99)
        assert e.value.code == "file_unreadable"

    @pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="needs /dev/zero")
    def test_device_refused(self):
        """Special files such as ``/dev/zero`` are refused, never read."""
        with pytest.raises(ImageError, match="not a regular file") as e:
            read_file("/dev/zero", 99)
        assert e.value.code == "file_unreadable"

    def test_empty(self, tmp_path):
        """A zero-byte file is ``file_unreadable``."""
        path = tmp_path / "a.jpg"
        path.write_bytes(b"")
        with pytest.raises(ImageError, match="is empty") as e:
            read_file(str(path), 99)
        assert e.value.code == "file_unreadable"

    def test_size_cap(self, tmp_path):
        """A file over the cap is ``too_large``."""
        path = tmp_path / "a.jpg"
        path.write_bytes(b"x" * 100)
        with pytest.raises(ImageError) as e:
            read_file(str(path), 99)
        assert e.value.code == "too_large"

    @pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root")
    def test_permission_denied(self, tmp_path):
        """A file that can't be opened is ``file_unreadable``."""
        path = tmp_path / "a.jpg"
        path.write_bytes(b"x")
        path.chmod(0)
        try:
            with pytest.raises(ImageError, match="cannot read") as e:
                read_file(str(path), 99)
            assert e.value.code == "file_unreadable"
        finally:
            path.chmod(0o600)


class TestLoadSource:
    """``load_source``: dispatching to the right reader for each source type."""

    def test_file(self, tmp_path, jpeg_bytes):
        """File sources report their path as the location."""
        path = tmp_path / "a.jpg"
        path.write_bytes(jpeg_bytes)
        loaded = load_source(resolve_source(str(path)), 10**6)
        assert (loaded.data, loaded.content_type, loaded.location) == (jpeg_bytes, "image/jpeg", str(path))

    def test_data(self, jpeg_bytes):
        """``data:`` sources report their media type and no location."""
        loaded = load_source(resolve_source(data_url(jpeg_bytes, "image/jpeg")), 10**6)
        assert (loaded.data, loaded.content_type, loaded.location) == (jpeg_bytes, "image/jpeg", None)

    def test_url_follows_server(self, server):
        """URL sources are downloaded and report the final URL."""
        loaded = load_source(resolve_source(server.url("/photo.jpg")), 10**7)
        assert loaded.location == server.url("/photo.jpg")
        assert loaded.content_type == "image/jpeg"

    def test_bytes(self, jpeg_bytes):
        """Raw bytes pass through unchanged."""
        assert load_source(resolve_source(jpeg_bytes), 10**6).data == jpeg_bytes

    def test_bytes_cap_and_empty(self):
        """Raw bytes over the cap are ``too_large``; empty bytes are ``invalid_url``."""
        with pytest.raises(ImageError) as e:
            load_source(resolve_source(b"x" * 100), 99)
        assert e.value.code == "too_large"
        with pytest.raises(ImageError) as e:
            load_source(resolve_source(b""), 99)
        assert e.value.code == "invalid_url"


class TestCheckExt:
    """``check_ext``: allowlist decisions and the advice given for rejected formats."""

    def test_optional_format_without_decoder(self, monkeypatch):
        """HEIC/AVIF with no decoder installed explain how to enable them."""
        monkeypatch.setattr(sources, "optional_decoder_exts", lambda: set())
        with pytest.raises(ImageError, match=r"pip install 'alt-text-generator\[heif\]'"):
            check_ext("heic", BASE)
        with pytest.raises(ImageError, match="AVIF support"):
            check_ext(".AVIF", BASE)

    def test_optional_format_with_decoder_but_not_allowed(self, monkeypatch):
        """A decodable format left out of the allowlist points at ALT_ALLOWED_EXT instead."""
        monkeypatch.setattr(sources, "optional_decoder_exts", lambda: {"heic", "heif", "avif"})
        with pytest.raises(ImageError, match="ALT_ALLOWED_EXT") as e:
            check_ext("heic", BASE)
        assert e.value.code == "unsupported_type"

    def test_optional_format_allowed(self):
        """Once in the allowlist, an optional format passes like any other."""
        assert check_ext("heic", BASE | {"heic"}) == ("heic", "ok")


class TestCheckDetectedFormat:
    """``check_detected_format``: judging the real format found by the signature check."""

    @pytest.mark.parametrize("fmt, allowed", [
        ("jpeg", {"jpg"}), ("jpeg", {"jpeg"}), ("tiff", {"tif"}), ("png", {"png"}),
    ])
    def test_allowed_including_aliases(self, fmt, allowed):
        """``jpeg``/``jpg`` and ``tiff``/``tif`` are treated as the same format."""
        check_detected_format(fmt, allowed)

    def test_not_allowed(self):
        """A real format outside the allowlist is ``unsupported_type``."""
        with pytest.raises(ImageError, match="actual format 'bmp'") as e:
            check_detected_format("bmp", {"jpg", "png"})
        assert e.value.code == "unsupported_type"

    def test_undecodable_gets_advice(self, monkeypatch):
        """A HEIC file with no decoder gets the install advice, whatever it was named."""
        monkeypatch.setattr(sources, "optional_decoder_exts", lambda: set())
        with pytest.raises(ImageError, match="optional decoder"):
            check_detected_format("heic", BASE)


class TestCheckSourcePolicy:
    """``check_source_policy``: switching off local files."""

    def test_files_blocked(self, tmp_path):
        """Local paths are ``blocked`` when local files are switched off."""
        with pytest.raises(ImageError, match="ALT_BLOCK_LOCAL_FILES") as e:
            check_source_policy(resolve_source(str(tmp_path / "a.jpg")), block_local_files=True)
        assert e.value.code == "blocked"

    @pytest.mark.parametrize("raw", ["https://x.test/a.jpg", "data:image/png;base64,AAAA", b"\xff\xd8"])
    def test_other_sources_unaffected(self, raw):
        """URLs, ``data:`` URLs and raw bytes are still accepted."""
        check_source_policy(resolve_source(raw), block_local_files=True)

    def test_files_allowed_by_default(self, tmp_path):
        """With the setting off, local files pass."""
        check_source_policy(resolve_source(str(tmp_path / "a.jpg")), block_local_files=False)
