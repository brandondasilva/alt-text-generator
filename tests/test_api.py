"""Tests for the Python API: ``generate_alt_text`` and ``Settings`` (``api`` module)."""

import pytest

import alt_text_generator
from alt_text_generator import (
    ImageError,
    ModelReply,
    Provider,
    Settings,
    generate_alt_text,
    register_provider,
)
from alt_text_generator import providers as providers_pkg
from conftest import chat_reply, make_image


@pytest.fixture
def photo(tmp_path):
    """A small PNG on disk."""
    path = tmp_path / "photo.png"
    path.write_bytes(make_image("PNG"))
    return path


def ollama(server, **fields):
    """Settings that point Ollama at the fake server."""
    return Settings(host=server.base, model="test-model", **fields)


def test_public_names():
    """The package exports the API, the provider interface and the version."""
    for name in ("generate_alt_text", "Settings", "AltTextResult", "ImageError", "Provider",
                 "ModelRequest", "ModelReply", "register_provider", "available_providers", "__version__"):
        assert hasattr(alt_text_generator, name), name


@pytest.mark.parametrize("kind", ["str", "path", "bytes", "bytearray"])
def test_source_types(server, photo, kind):
    """Paths as ``str`` or ``Path`` and raw bytes are all accepted."""
    source = {"str": str(photo), "path": photo, "bytes": photo.read_bytes(),
              "bytearray": bytearray(photo.read_bytes())}[kind]
    server.ollama_replies = [{"response": "A red square.", "done_reason": "stop"}]
    result = generate_alt_text(source, ollama(server))
    assert (result["success"], result["alt_text"]) == (True, "A red square.")
    assert result["source_type"] == ("file" if kind in ("str", "path") else "bytes")


def test_url_source(server):
    """A URL works like on the command line."""
    server.ollama_replies = [{"response": "A red rectangle.", "done_reason": "stop"}]
    result = generate_alt_text(server.url("/photo.jpg"), ollama(server))
    assert (result["source_type"], result["source_url"]) == ("url", server.url("/photo.jpg"))


def test_keyword_overrides(server, photo):
    """Keyword arguments override ``Settings`` fields."""
    server.ollama_replies = [{"response": "Short.", "done_reason": "stop"}]
    result = generate_alt_text(photo, ollama(server, max_chars=200), max_chars=90, context="a gig")
    assert result["max_chars"] == 90
    assert "Context hint: a gig" in server.ollama_requests[0]["prompt"]


def test_settings_outrank_environment(server, photo, monkeypatch):
    """Settings beat environment variables, which fill in what settings leave out."""
    monkeypatch.setenv("ALT_MAX_CHARS", "50")
    monkeypatch.setenv("ALT_MAX_EDGE", "100")
    result = generate_alt_text(photo, ollama(server, max_chars=80, dry_run=True))
    assert result["effective_options"]["max_chars"] == 80
    assert result["effective_options"]["max_edge"] == 100


def test_environ_can_be_ignored(server, photo, monkeypatch):
    """``environ={}`` ignores the process environment."""
    monkeypatch.setenv("ALT_MAX_CHARS", "50")
    result = generate_alt_text(photo, ollama(server, dry_run=True), environ={})
    assert result["max_chars"] is None


def test_failure_is_returned(tmp_path):
    """By default a failed request comes back as a result, not an exception."""
    result = generate_alt_text(tmp_path / "missing.jpg", dry_run=True)
    assert (result["success"], result["error_code"]) == (False, "file_not_found")


def test_raise_on_error(tmp_path):
    """``raise_on_error=True`` raises ``ImageError`` carrying the code and the result."""
    with pytest.raises(ImageError) as e:
        generate_alt_text(tmp_path / "missing.jpg", dry_run=True, raise_on_error=True)
    assert e.value.code == "file_not_found"
    assert e.value.result["source_type"] == "file"


@pytest.mark.parametrize("field, value", [
    ("max_chars", "lots"), ("max_chars", True), ("timeout", [1]), ("context", 5), ("provider", ""),
    ("target", "print"),
])
def test_bad_setting_is_invalid_config(photo, field, value):
    """A setting of the wrong type is reported as ``invalid_config`` naming it."""
    result = generate_alt_text(photo, **{field: value}, dry_run=True)
    assert result["error_code"] == "invalid_config"
    assert field in result["error"]


def test_numeric_strings_are_converted(server, photo):
    """Values that convert cleanly, like ``"125"``, are accepted."""
    result = generate_alt_text(photo, ollama(server, dry_run=True), max_chars="125")
    assert result["max_chars"] == 125


def test_programming_errors_raise(photo):
    """An unknown keyword or unsupported source type raises ``TypeError`` straight away."""
    with pytest.raises(TypeError):
        generate_alt_text(photo, max_chars_typo=5)
    with pytest.raises(TypeError, match="source must be"):
        generate_alt_text(12345)


def test_target_setting(server, photo):
    """``target="both"`` returns a web and a social variant."""
    server.ollama_replies = [{"response": "A square.", "done_reason": "stop"},
                             {"response": "A bright red square.", "done_reason": "stop"}]
    result = generate_alt_text(photo, ollama(server, target="both"))
    assert list(result["variants"]) == ["web", "social"]
    assert result["variants"]["social"]["alt_text"] == "A bright red square."


def test_per_target_limit_settings(server, photo):
    """``max_chars_web`` and ``max_chars_social`` set each target's budget."""
    server.ollama_replies = [{"response": "A square.", "done_reason": "stop"},
                             {"response": "A bright red square.", "done_reason": "stop"}]
    result = generate_alt_text(photo, ollama(server, target="both"), max_chars_web=50, max_chars_social=200)
    assert {t: v["max_chars"] for t, v in result["variants"].items()} == {"web": 50, "social": 200}


def test_api_key_hidden_from_settings_repr():
    """The API key never shows up in a printed ``Settings``."""
    assert "sk-secret" not in repr(Settings(api_key="sk-secret"))


def test_openai_with_settings(server, photo):
    """``provider="openai"`` with a key in settings reaches the OpenAI-compatible endpoint."""
    server.openai_replies = [chat_reply("A red square.")]
    result = generate_alt_text(photo, provider="openai", model="vision-1",
                               host=server.url("/v1"), api_key="sk-test")
    assert (result["success"], result["alt_text"]) == (True, "A red square.")
    assert result["effective_options"]["provider"] == "openai"
    assert "sk-test" not in str(result)
    assert server.openai_headers[0]["Authorization"] == "Bearer sk-test"


def test_custom_provider(photo, monkeypatch):
    """A registered provider runs the whole pipeline: condense passes included."""
    monkeypatch.setattr(providers_pkg, "_REGISTRY", dict(providers_pkg._REGISTRY))
    seen = []

    @register_provider
    class Canned(Provider):
        """Replies long first, then short."""

        name = "canned"
        default_host = "http://canned.invalid"
        default_model = "canned-1"

        def generate(self, request):
            """Record the request and give the next canned reply."""
            seen.append(request)
            text = "A very long description that does not fit." if len(seen) == 1 else "Short one."
            return ModelReply(text, "stop", eval_count=3)

    result = generate_alt_text(photo, provider="canned", max_chars=20)
    assert (result["success"], result["alt_text"], result["model"]) == (True, "Short one.", "canned-1")
    assert seen[0].image_b64 and seen[1].image_b64 is None          # condense is text-only
    assert [a["kind"] for a in result["attempts"]] == ["generate", "condense"]
