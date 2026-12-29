"""Tests for input parsing, stdin reading and option precedence (``options`` module)."""

import io
import sys

import pytest

from alt_text_generator.cli import parse_args
from alt_text_generator.config import DEFAULTS, load_env
from alt_text_generator.errors import ImageError
from alt_text_generator.options import (
    STDIN_SLACK_BYTES,
    apply_options,
    limit_for,
    parse_input,
    read_payload,
)
from alt_text_generator.providers import OllamaProvider
from conftest import make_image


class TestParseInput:
    """``parse_input``: bare URLs, JSON payloads and malformed input."""

    def test_bare_url(self):
        """A plain URL comes back unchanged with no options."""
        assert parse_input("https://x.test/a.jpg") == ("https://x.test/a.jpg", {})

    def test_strips_wrapping_quotes(self):
        """Single or double quotes added by a shell are removed."""
        assert parse_input("'https://x.test/a.jpg'")[0] == "https://x.test/a.jpg"
        assert parse_input('"https://x.test/a.jpg"')[0] == "https://x.test/a.jpg"

    def test_json_object(self):
        """A JSON object yields its URL and keeps the other keys as options."""
        url, opts = parse_input('{"url": "https://x.test/a.jpg", "max_chars": 125}')
        assert url == "https://x.test/a.jpg"
        assert opts["max_chars"] == 125

    @pytest.mark.parametrize("key", ["url", "image_url", "path", "file", "thumbnail", "value", "payload"])
    def test_url_key_aliases(self, key):
        """Every supported key name can carry the source; whitespace is trimmed."""
        assert parse_input(f'{{"{key}": " https://x.test/a.jpg "}}')[0] == "https://x.test/a.jpg"

    def test_url_key_priority(self):
        """``url`` wins over later aliases when several are present."""
        url, _ = parse_input('{"thumbnail": "https://x.test/t.jpg", "url": "https://x.test/u.jpg"}')
        assert url == "https://x.test/u.jpg"

    @pytest.mark.parametrize("raw", [None, "", "   ", "{}", '{"url": ""}', '{"url": 5}'])
    def test_missing_url(self, raw):
        """Empty input or a payload without a usable URL is ``invalid_url``."""
        with pytest.raises(ImageError) as e:
            parse_input(raw)
        assert e.value.code == "invalid_url"

    def test_invalid_json(self):
        """Text that starts with ``{`` but isn't JSON gets a clear error."""
        with pytest.raises(ImageError, match="not valid JSON"):
            parse_input("{not json")

    def test_json_not_object(self):
        """A JSON array isn't parsed as JSON; it is treated as a bare URL string."""
        assert parse_input('["https://x.test/a.jpg"]')[1] == {}


def resolved(argv, opts, environ=None):
    """Parse ``argv`` (after a dummy URL), apply ``opts`` and ``environ``, and return the namespace."""
    args = parse_args(["https://x.test/a.jpg", *argv])
    apply_options(args, opts, load_env(environ or {}))
    return args


class TestApplyOptions:
    """``apply_options``: precedence, type casting and clamping."""

    def test_built_in_defaults(self):
        """With no flags, payload or environment, built-in defaults apply."""
        a = resolved([], {})
        assert a.max_chars == 0
        assert a.context == ""
        assert a.num_predict is None                  # derived later from max_chars
        assert (a.provider, a.model, a.host, a.api_key) == (
            "ollama", OllamaProvider.default_model, OllamaProvider.default_host, None)
        assert a.attempts == DEFAULTS["attempts"]
        assert (a.max_mb, a.max_bytes) == (25.0, 25 * 1024 * 1024)
        assert (a.block_private_urls, a.block_local_files, a.dry_run) == (False, False, False)
        assert a.allow_unicode is False                # output is ASCII-only by default

    def test_environment_fills_unset_options(self):
        """Environment variables, including ``ALT_MAX_CHARS``, fill what flags and payload leave."""
        a = resolved([], {}, {"ALT_MAX_CHARS": "125", "OLLAMA_MODEL": "llava", "ALT_MAX_MB": "2",
                              "ALT_ALLOW_UNICODE": "1"})
        assert (a.max_chars, a.model, a.max_bytes, a.allow_unicode) == (125, "llava", 2 * 1024 * 1024, True)

    def test_payload_beats_environment(self):
        """A payload value overrides the environment."""
        assert resolved([], {"max_chars": 80}, {"ALT_MAX_CHARS": "125"}).max_chars == 80

    def test_payload_fills_unset_flags(self):
        """Payload values are cast to the right type and fill unset options."""
        a = resolved([], {"max_chars": "125", "model": "llava", "context": " gig "})
        assert a.max_chars == 125
        assert a.model == "llava"
        assert a.context == "gig"

    def test_cli_flag_beats_payload(self):
        """An explicit CLI flag overrides the same key in the payload."""
        a = resolved(["--max-chars", "100", "--context", "cli"], {"max_chars": 125, "context": "p"})
        assert a.max_chars == 100
        assert a.context == "cli"

    def test_minimums_are_clamped(self):
        """Payload values below an option's minimum are raised to that minimum."""
        a = resolved([], {"attempts": 0, "max_edge": 10, "num_ctx": 1, "timeout": 1,
                          "fetch_timeout": 0, "max_mb": 0})
        assert (a.attempts, a.max_edge, a.num_ctx, a.timeout, a.fetch_timeout, a.max_mb) == (
            1, 64, 1024, 5, 1, 0.1)

    def test_cli_flags_are_clamped_too(self):
        """CLI flags below the minimum are raised as well."""
        a = resolved(["--max-chars", "-5", "--max-edge", "1", "--num-ctx", "2"], {})
        assert (a.max_chars, a.max_edge, a.num_ctx) == (0, 64, 1024)

    def test_negative_num_predict_means_unlimited(self):
        """Any negative ``num_predict`` is normalised to ``-1``."""
        assert resolved([], {"num_predict": -50}).num_predict == -1

    @pytest.mark.parametrize("value", [0, "0", False, True])
    def test_max_chars_explicit_no_limit(self, value):
        """``0``, ``"0"`` and booleans all mean no character limit."""
        assert resolved([], {"max_chars": value}).max_chars == 0

    def test_bad_type_raises(self):
        """A value that can't be cast raises ``invalid_url`` naming the key."""
        with pytest.raises(ImageError, match="max_chars must be a int"):
            resolved([], {"max_chars": "lots"})

    def test_empty_and_none_payload_values_ignored(self):
        """Empty strings and ``None`` in the payload count as not set."""
        a = resolved([], {"model": "", "attempts": None})
        assert a.model == OllamaProvider.default_model
        assert a.attempts == DEFAULTS["attempts"]

    @pytest.mark.parametrize("value, expected", [
        (True, True), ("yes", True), (1, True), ("false", False), (0, False),
    ])
    def test_payload_allow_unicode(self, value, expected):
        """``allow_unicode`` accepts JSON booleans, 0/1 and on/off words."""
        assert resolved([], {"allow_unicode": value}).allow_unicode is expected

    def test_payload_allow_unicode_invalid(self):
        """A value that isn't recognisably on or off is ``invalid_url``."""
        with pytest.raises(ImageError, match="allow_unicode must be a boolean"):
            resolved([], {"allow_unicode": "sometimes"})

    def test_target(self):
        """The target defaults to web and accepts any case from the payload; bad values are refused."""
        assert resolved([], {}).target == "web"
        assert resolved([], {"target": " BOTH "}).target == "both"
        assert resolved(["--target", "social"], {"target": "both"}).target == "social"
        with pytest.raises(ImageError, match="target must be one of web, social, both"):
            resolved([], {"target": "print"})

    def test_per_target_limits(self):
        """Per-target limits are unset by default, follow the usual precedence, and accept 0 or false."""
        a = resolved([], {})
        assert (a.max_chars_web, a.max_chars_social) == (None, None)
        a = resolved(["--max-chars-web", "90"], {"max_chars_web": 50, "max_chars_social": "300"},
                     {"ALT_MAX_CHARS_SOCIAL": "200"})
        assert (a.max_chars_web, a.max_chars_social) == (90, 300)
        assert resolved([], {"max_chars_social": False}).max_chars_social == 0
        assert resolved(["--max-chars-web", "-4"], {}).max_chars_web == 0

    def test_limit_for(self):
        """A target's own limit wins, 0 included; unset, it follows ``max_chars``."""
        a = resolved(["--max-chars", "100", "--max-chars-social", "0"], {})
        assert (limit_for(a, "web"), limit_for(a, "social")) == (100, 0)

    def test_payload_dry_run(self):
        """Only a literal ``true`` in the payload turns on dry run."""
        assert resolved([], {"dry_run": True}).dry_run is True
        assert resolved([], {"dry_run": "yes"}).dry_run is False

    def test_host_normalised(self):
        """Hosts from any layer are normalised (scheme added, trailing slash removed)."""
        assert resolved([], {"host": "http://h:1/"}).host == "http://h:1"
        assert resolved(["--host", "0.0.0.0:11434"], {}).host == "http://localhost:11434"
        assert resolved([], {}, {"OLLAMA_HOST": "gpu-box"}).host == "http://gpu-box:11434"

    def test_security_settings_ignore_payload(self):
        """A payload can't switch the security settings on or off."""
        a = resolved([], {"block_private_urls": False, "block_local_files": False},
                     {"ALT_BLOCK_PRIVATE_URLS": "1", "ALT_BLOCK_LOCAL_FILES": "yes"})
        assert (a.block_private_urls, a.block_local_files) == (True, True)
        assert resolved(["--block-local-files"], {}).block_local_files is True

    def test_payload_host_refused_while_blocking(self):
        """With private URLs blocked, a payload may not redirect model requests elsewhere."""
        with pytest.raises(ImageError, match="may not set 'host'") as e:
            resolved(["--block-private-urls"], {"host": "http://10.0.0.5:11434"})
        assert e.value.code == "blocked"
        assert resolved(["--block-private-urls", "--host", "h:1"], {}).host == "http://h:1"


class TestResolveConnection:
    """Provider, host, model and API key: flags and payload, then ``ALT_*``, then the provider's own."""

    def test_ollama_reads_its_own_variables(self):
        """``OLLAMA_HOST`` and ``OLLAMA_MODEL`` still work, with Ollama's default port."""
        a = resolved([], {}, {"OLLAMA_HOST": "gpu-box", "OLLAMA_MODEL": "llava"})
        assert (a.provider, a.host, a.model) == ("ollama", "http://gpu-box:11434", "llava")

    def test_alt_variables_beat_provider_variables(self):
        """``ALT_HOST`` and ``ALT_MODEL`` win over ``OLLAMA_HOST`` and ``OLLAMA_MODEL``."""
        a = resolved([], {}, {"ALT_HOST": "a-box", "OLLAMA_HOST": "o-box",
                              "ALT_MODEL": "a", "OLLAMA_MODEL": "o"})
        assert (a.host, a.model) == ("http://a-box:11434", "a")

    def test_openai_defaults_and_variables(self):
        """OpenAI reads ``OPENAI_BASE_URL`` and ``OPENAI_API_KEY``, and ignores Ollama's variables."""
        env = {"ALT_PROVIDER": "openai", "ALT_MODEL": "vision-1", "OLLAMA_HOST": "o-box"}
        a = resolved([], {}, env)
        assert (a.provider, a.host, a.api_key) == ("openai", "https://api.openai.com/v1", None)
        a = resolved([], {}, env | {"OPENAI_BASE_URL": "localhost:1234/v1", "OPENAI_API_KEY": "sk-o"})
        assert (a.host, a.api_key) == ("http://localhost:1234/v1", "sk-o")   # no port added

    def test_alt_api_key_wins(self):
        """``ALT_API_KEY`` is used before the provider's own key variable."""
        env = {"ALT_PROVIDER": "openai", "ALT_MODEL": "m", "ALT_API_KEY": "sk-a", "OPENAI_API_KEY": "sk-o"}
        assert resolved([], {}, env).api_key == "sk-a"

    def test_flag_and_payload_choose_provider(self):
        """``--provider`` beats the payload, which beats ``ALT_PROVIDER``."""
        env = {"ALT_PROVIDER": "ollama", "ALT_MODEL": "m"}
        assert resolved([], {"provider": "OpenAI"}, env).provider == "openai"
        assert resolved(["--provider", "ollama"], {"provider": "openai"}, env).provider == "ollama"

    def test_model_required_without_default(self):
        """A provider with no default model needs one set explicitly."""
        with pytest.raises(ImageError, match="no default model.*ALT_MODEL") as e:
            resolved(["--provider", "openai"], {})
        assert e.value.code == "invalid_config"

    @pytest.mark.parametrize("how", ["flag", "env", "payload"])
    def test_unknown_provider(self, how):
        """An unknown provider is ``invalid_config``, wherever it was set."""
        argv, opts, env = {"flag": (["--provider", "nope"], {}, {}),
                           "env": ([], {}, {"ALT_PROVIDER": "nope"}),
                           "payload": ([], {"provider": "nope"}, {})}[how]
        with pytest.raises(ImageError, match="unknown provider") as e:
            resolved(argv, opts, env)
        assert e.value.code == "invalid_config"

    def test_bad_provider_host_variable_names_it(self):
        """A malformed ``OLLAMA_HOST`` is reported under its own name."""
        with pytest.raises(ImageError, match="OLLAMA_HOST") as e:
            resolved([], {}, {"OLLAMA_HOST": "ftp://x"})
        assert e.value.code == "invalid_config"

    @pytest.mark.parametrize("key, value", [("host", "http://evil.test"), ("provider", "openai")])
    def test_payload_cannot_redirect_api_key(self, key, value):
        """With an API key configured, the payload may not choose where requests go."""
        env = {"ALT_API_KEY": "sk-a", "ALT_MODEL": "m"}
        with pytest.raises(ImageError, match=f"may not set {key} while an API key") as e:
            resolved([], {key: value}, env)
        assert e.value.code == "blocked"
        assert resolved(["--host", "http://ok.test"], {}, env).api_key == "sk-a"   # flags are trusted

    def test_payload_cannot_set_provider_while_blocking(self):
        """With private URLs blocked, ``provider`` is locked like ``host``."""
        with pytest.raises(ImageError, match="may not set 'provider'") as e:
            resolved(["--block-private-urls"], {"provider": "openai"})
        assert e.value.code == "blocked"

    def test_payload_cannot_supply_api_key(self):
        """An ``api_key`` in the payload is ignored."""
        assert resolved([], {"api_key": "sk-payload"}).api_key is None


class FakeStdin:
    """Stand-in for ``sys.stdin`` with a binary ``buffer``, as when input is piped."""

    def __init__(self, data: bytes, tty: bool = False):
        """Hold ``data`` for reading; ``tty`` mimics an interactive terminal."""
        self.buffer = io.BytesIO(data)
        self._tty = tty

    def isatty(self) -> bool:
        """Report whether this pretends to be a terminal."""
        return self._tty


class TestReadPayload:
    """``read_payload``: telling piped text apart from piped image bytes."""

    def test_text(self, monkeypatch):
        """UTF-8 text is decoded and stripped (a leading BOM included)."""
        monkeypatch.setattr(sys, "stdin", FakeStdin(b"\xef\xbb\xbf https://x.test/a.jpg\n"))
        assert read_payload(10**6) == "https://x.test/a.jpg"

    @pytest.mark.parametrize("fmt", ["JPEG", "PNG", "GIF", "BMP", "TIFF", "WEBP"])
    def test_image_bytes(self, monkeypatch, fmt):
        """Every supported image format is returned as raw bytes, never decoded as text."""
        data = make_image(fmt)
        monkeypatch.setattr(sys, "stdin", FakeStdin(data))
        assert read_payload(10**6) == data

    def test_terminal_and_empty(self, monkeypatch):
        """An interactive terminal, empty input and blank text all give ``None``."""
        monkeypatch.setattr(sys, "stdin", FakeStdin(b"x", tty=True))
        assert read_payload(10**6) is None
        monkeypatch.setattr(sys, "stdin", FakeStdin(b""))
        assert read_payload(10**6) is None
        monkeypatch.setattr(sys, "stdin", FakeStdin(b"  \n"))
        assert read_payload(10**6) is None

    def test_too_large(self, monkeypatch):
        """Stdin beyond twice the image cap plus slack is ``too_large``."""
        monkeypatch.setattr(sys, "stdin", FakeStdin(b"a" * (20 + STDIN_SLACK_BYTES + 1)))
        with pytest.raises(ImageError) as e:
            read_payload(10)
        assert e.value.code == "too_large"
