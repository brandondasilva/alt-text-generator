import pytest

from alt_text_generator.cli import parse_args
from alt_text_generator.config import ENV
from alt_text_generator.errors import ImageError
from alt_text_generator.options import apply_options, parse_input


class TestParseInput:
    def test_bare_url(self):
        assert parse_input("https://x.test/a.jpg") == ("https://x.test/a.jpg", {})

    def test_strips_wrapping_quotes(self):
        assert parse_input("'https://x.test/a.jpg'")[0] == "https://x.test/a.jpg"
        assert parse_input('"https://x.test/a.jpg"')[0] == "https://x.test/a.jpg"

    def test_json_object(self):
        url, opts = parse_input('{"url": "https://x.test/a.jpg", "max_chars": 125}')
        assert url == "https://x.test/a.jpg"
        assert opts["max_chars"] == 125

    @pytest.mark.parametrize("key", ["url", "image_url", "thumbnail", "value", "payload"])
    def test_url_key_aliases(self, key):
        assert parse_input(f'{{"{key}": " https://x.test/a.jpg "}}')[0] == "https://x.test/a.jpg"

    def test_url_key_priority(self):
        url, _ = parse_input('{"thumbnail": "https://x.test/t.jpg", "url": "https://x.test/u.jpg"}')
        assert url == "https://x.test/u.jpg"

    @pytest.mark.parametrize("raw", [None, "", "   ", "{}", '{"url": ""}', '{"url": 5}'])
    def test_missing_url(self, raw):
        with pytest.raises(ImageError) as e:
            parse_input(raw)
        assert e.value.code == "invalid_url"

    def test_invalid_json(self):
        with pytest.raises(ImageError, match="not valid JSON"):
            parse_input("{not json")

    def test_json_not_object(self):
        # A JSON array doesn't start with "{", so it is treated as a bare URL string.
        assert parse_input('["https://x.test/a.jpg"]')[1] == {}


def resolved(argv, opts):
    args = parse_args(["https://x.test/a.jpg", *argv])
    apply_options(args, opts)
    return args


class TestApplyOptions:
    def test_defaults_come_from_env(self):
        a = resolved([], {})
        assert a.max_chars == 0
        assert a.context == ""
        assert a.attempts == ENV["attempts"]
        assert a.model == ENV["model"]
        assert a.host == ENV["host"]
        assert a.dry_run is False

    def test_payload_fills_unset_flags(self):
        a = resolved([], {"max_chars": "125", "model": "llava", "context": " gig "})
        assert a.max_chars == 125
        assert a.model == "llava"
        assert a.context == "gig"

    def test_cli_flag_beats_payload(self):
        a = resolved(["--max-chars", "100", "--context", "cli"], {"max_chars": 125, "context": "p"})
        assert a.max_chars == 100
        assert a.context == "cli"

    def test_minimums_are_clamped(self):
        a = resolved([], {"attempts": 0, "max_edge": 10, "num_ctx": 1, "timeout": 1})
        assert (a.attempts, a.max_edge, a.num_ctx, a.timeout) == (1, 64, 1024, 5)

    def test_negative_num_predict_means_unlimited(self):
        assert resolved([], {"num_predict": -50}).num_predict == -1

    @pytest.mark.parametrize("value", [0, "0", False, True])
    def test_max_chars_explicit_no_limit(self, value):
        assert resolved([], {"max_chars": value}).max_chars == 0

    def test_bad_type_raises(self):
        with pytest.raises(ImageError, match="max_chars must be a int"):
            resolved([], {"max_chars": "lots"})

    def test_empty_and_none_payload_values_ignored(self):
        a = resolved([], {"model": "", "attempts": None})
        assert a.model == ENV["model"]
        assert a.attempts == ENV["attempts"]

    def test_payload_dry_run(self):
        assert resolved([], {"dry_run": True}).dry_run is True
        assert resolved([], {"dry_run": "yes"}).dry_run is False

    def test_host_trailing_slash_stripped(self):
        assert resolved([], {"host": "http://h:1/"}).host == "http://h:1"
