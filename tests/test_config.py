"""Tests for reading and validating settings (``config`` module)."""

import pytest

from alt_text_generator import config
from alt_text_generator.config import (
    BASE_ALLOWED_EXT,
    DEFAULTS,
    load_env,
    normalize_host,
    parse_bool,
    parse_ext_list,
)
from alt_text_generator.errors import ImageError


class TestLoadEnv:
    """``load_env``: environment variables over built-in defaults."""

    def test_defaults(self):
        """An empty environment gives the built-in defaults."""
        env = load_env({})
        for key in ("provider", "target", "host", "model", "api_key", "keep_alive", "num_ctx", "num_predict",
                    "max_chars", "max_chars_web", "max_chars_social", "attempts",
                    "timeout", "fetch_timeout", "max_mb", "max_edge", "block_private_urls",
                    "block_local_files", "exit_zero", "allow_unicode"):
            assert env[key] == DEFAULTS[key], key
        assert env["max_bytes"] == 25 * 1024 * 1024
        assert env["max_edge"] == 1024                 # it was 1028, a typo
        assert BASE_ALLOWED_EXT <= env["allowed_ext"]
        assert env["provider"] == "ollama"
        assert env["host"] is None and env["model"] is None    # the provider fills these in

    def test_values_parsed(self):
        """Numbers, booleans, lists and names are parsed; the host is checked but kept as written."""
        env = load_env({
            "ALT_PROVIDER": " OpenAI ", "ALT_HOST": "box:9000", "ALT_MODEL": "m", "ALT_API_KEY": "k",
            "ALT_NUM_CTX": "4096", "ALT_TIMEOUT": "12.5",
            "ALT_MAX_MB": "1.5", "ALT_ALLOWED_EXT": "jpg,.PNG", "ALT_BLOCK_PRIVATE_URLS": "on",
            "ALT_NUM_PREDICT": "-7", "ALT_EXIT_ZERO": "TRUE",
        })
        assert (env["provider"], env["host"]) == ("openai", "box:9000")
        assert (env["model"], env["api_key"]) == ("m", "k")
        assert (env["num_ctx"], env["timeout"], env["num_predict"]) == (4096, 12.5, -1)
        assert env["max_bytes"] == int(1.5 * 1024 * 1024)
        assert env["allowed_ext"] == {"jpg", "png"}
        assert env["block_private_urls"] is True and env["exit_zero"] is True

    def test_empty_values_mean_default(self):
        """A variable set to an empty or blank string counts as unset."""
        assert load_env({"ALT_NUM_CTX": " ", "OLLAMA_MODEL": ""})["num_ctx"] == DEFAULTS["num_ctx"]

    def test_minimums(self):
        """Values below a setting's minimum are raised to it."""
        env = load_env({"ALT_ATTEMPTS": "0", "ALT_NUM_CTX": "1", "ALT_MAX_EDGE": "2", "ALT_MAX_CHARS": "-3"})
        assert (env["attempts"], env["num_ctx"], env["max_edge"], env["max_chars"]) == (1, 1024, 64, 0)

    @pytest.mark.parametrize("name, value", [
        ("ALT_TIMEOUT", "abc"), ("ALT_NUM_CTX", "8k"), ("ALT_MAX_CHARS_WEB", "short"),
        ("ALT_NUM_PREDICT", "1.5"),
        ("ALT_BLOCK_LOCAL_FILES", "maybe"), ("ALT_HOST", "ftp://x"), ("ALT_TARGET", "print"),
    ])
    def test_bad_values_are_invalid_config(self, name, value):
        """A malformed value names its variable instead of crashing."""
        with pytest.raises(ImageError) as e:
            load_env({name: value})
        assert e.value.code == "invalid_config"
        assert name in str(e.value)

    def test_reads_os_environ_by_default(self, monkeypatch):
        """With no mapping given, the real environment is used, at call time."""
        monkeypatch.setenv("ALT_MODEL", "late-model")
        assert load_env()["model"] == "late-model"


class TestNormalizeHost:
    """``normalize_host``: every reasonable way of writing the Ollama address."""

    @pytest.mark.parametrize("value, expected", [
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("localhost", "http://localhost:11434"),
        ("localhost:8080", "http://localhost:8080"),
        ("0.0.0.0:11434", "http://localhost:11434"),
        ("0.0.0.0", "http://localhost:11434"),
        ("[::]:11434", "http://localhost:11434"),
        ("192.168.1.20", "http://192.168.1.20:11434"),
        ("[::1]:11434", "http://[::1]:11434"),
        ("HTTPS://Ollama.Example.com", "https://ollama.example.com"),
        ("https://example.com/ollama/", "https://example.com/ollama"),
        ("http://user:pw@box:1234", "http://user:pw@box:1234"),
    ])
    def test_forms(self, value, expected):
        """Scheme and default port are added only when missing; bind-all becomes localhost."""
        assert normalize_host(value) == expected

    @pytest.mark.parametrize("value", ["", "ftp://box", "http://", "box:notaport"])
    def test_invalid(self, value):
        """Empty, non-http, hostless or bad-port values are ``invalid_config``."""
        with pytest.raises(ImageError) as e:
            normalize_host(value)
        assert e.value.code == "invalid_config"


class TestParsers:
    """The small value parsers."""

    @pytest.mark.parametrize("value, expected", [
        ("1", True), ("yes", True), ("On", True), ("0", False), ("FALSE", False), ("off", False),
    ])
    def test_parse_bool(self, value, expected):
        """Common spellings of on and off are accepted in any case."""
        assert parse_bool(value, "exit_zero") is expected

    def test_parse_bool_default(self):
        """``None`` gives the setting's default."""
        assert parse_bool(None, "exit_zero") is DEFAULTS["exit_zero"]

    def test_parse_ext_list(self):
        """Extensions are lowercased, dots and blanks dropped."""
        assert parse_ext_list(" JPG, .png,,webp ") == {"jpg", "png", "webp"}

    def test_default_allowed_ext_includes_installed_decoders(self, monkeypatch):
        """With no list set, formats from installed optional decoders are added."""
        monkeypatch.setattr(config, "optional_decoder_exts", lambda: {"heic", "heif"})
        assert parse_ext_list(None) == set(BASE_ALLOWED_EXT) | {"heic", "heif"}
        monkeypatch.setattr(config, "optional_decoder_exts", lambda: set())
        assert parse_ext_list(None) == set(BASE_ALLOWED_EXT)
