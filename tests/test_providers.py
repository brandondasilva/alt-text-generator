"""Tests for the provider registry and the built-in adapters (``providers`` package)."""

from types import SimpleNamespace

import pytest

from alt_text_generator import providers
from alt_text_generator.errors import ImageError
from alt_text_generator.providers import (
    ModelReply,
    ModelRequest,
    OllamaProvider,
    OpenAIProvider,
    Provider,
    available_providers,
    get_provider,
    register_provider,
)
from conftest import chat_reply


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    """Give each test its own copy of the registry, so registrations don't leak."""
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_entry_points_loaded", False)


def request(prompt="Describe.", image="aW1n", max_tokens=-1, temperature=0.2, num_ctx=8192):
    """Build a ``ModelRequest`` with test defaults (``image`` is base64 for "img")."""
    return ModelRequest(prompt, image, max_tokens, temperature, num_ctx)


class EchoProvider(Provider):
    """A provider that answers with its own prompt, for registry tests."""

    name = "echo"
    default_host = "http://echo.test"
    default_model = "echo-1"

    def generate(self, request):
        """Return the prompt as the reply."""
        return ModelReply(request.prompt, "stop")


# ------------------------------------------------------------------ registry -----

class TestRegistry:
    """Finding providers by name, and adding new ones."""

    def test_built_ins(self):
        """Ollama and OpenAI-compatible are always available, case-insensitively."""
        assert {"ollama", "openai"} <= set(available_providers())
        assert get_provider("OpenAI") is OpenAIProvider
        assert get_provider(" ollama ") is OllamaProvider

    def test_unknown_lists_available(self):
        """An unknown name is ``invalid_config`` and says what exists."""
        with pytest.raises(ImageError, match="unknown provider 'nope'.*ollama.*openai") as e:
            get_provider("nope")
        assert e.value.code == "invalid_config"

    def test_register_as_decorator(self):
        """``register_provider`` returns the class, so it works as a decorator."""
        assert register_provider(EchoProvider) is EchoProvider
        assert get_provider("echo") is EchoProvider
        assert "echo" in available_providers()

    @pytest.mark.parametrize("bad", [object, "echo", type("Nameless", (Provider,), {})])
    def test_register_rejects_non_providers(self, bad):
        """Only named ``Provider`` subclasses can be registered."""
        with pytest.raises(TypeError):
            register_provider(bad)

    def test_entry_point_plugins(self, monkeypatch):
        """Providers declared under the entry-point group are found by name; broken ones are skipped."""
        def load_broken():
            raise ImportError("missing dependency")

        points = [SimpleNamespace(name="echo", load=lambda: EchoProvider),
                  SimpleNamespace(name="broken", load=load_broken)]
        monkeypatch.setattr(providers, "entry_points",
                            lambda group: points if group == providers.ENTRY_POINT_GROUP else [])
        assert get_provider("echo") is EchoProvider
        assert "broken" not in available_providers()

    def test_api_key_hidden_from_repr(self):
        """A provider's repr shows host and model but never the key."""
        text = repr(OpenAIProvider(host="https://x.test/v1", model="m", api_key="sk-secret"))
        assert "sk-secret" not in text and "model='m'" in text


# -------------------------------------------------------------------- ollama -----

class TestOllama:
    """``OllamaProvider`` against the fake server."""

    def test_request_and_reply(self, server):
        """Sends Ollama's native payload and maps its timing fields."""
        server.ollama_replies = [{"response": " A cat. ", "done_reason": "stop", "eval_count": 4,
                                  "prompt_eval_count": 90, "total_duration": 3_000_000,
                                  "load_duration": 1_000_000}]
        p = OllamaProvider(host=server.base, model="m", keep_alive="5m")
        reply = p.generate(request(max_tokens=50, num_ctx=4096))
        assert reply == ModelReply("A cat.", "stop", 4, 90, 3, 1)
        (sent,) = server.ollama_requests
        assert (sent["model"], sent["keep_alive"], sent["images"]) == ("m", "5m", ["aW1n"])
        assert sent["options"]["num_predict"] == 50 and sent["options"]["num_ctx"] == 4096

    def test_text_only(self, server):
        """No image means no ``images`` field."""
        OllamaProvider(host=server.base, model="m").generate(request(image=None))
        assert "images" not in server.ollama_requests[0]

    def test_unreachable(self):
        """A refused connection is ``model_error`` naming Ollama."""
        with pytest.raises(ImageError, match="cannot reach Ollama") as e:
            OllamaProvider(host="http://127.0.0.1:9", model="m", timeout=5).generate(request())
        assert e.value.code == "model_error"


# -------------------------------------------------------------------- openai -----

def openai(server, **kwargs):
    """An ``OpenAIProvider`` pointed at the fake server's ``/v1``."""
    return OpenAIProvider(host=server.url("/v1"), model=kwargs.pop("model", "vision-1"), **kwargs)


class TestOpenAI:
    """``OpenAIProvider`` against the fake server's ``/v1/chat/completions``."""

    def test_image_request(self, server):
        """The prompt and image go in one user message; the reply and usage are mapped."""
        server.openai_replies = [chat_reply(" A dog runs. ")]
        reply = openai(server, api_key="sk-test").generate(request(max_tokens=60, temperature=0.15))
        assert (reply.text, reply.done_reason, reply.eval_count, reply.prompt_eval_count) == (
            "A dog runs.", "stop", 10, 30)
        assert reply.total_duration_ms is not None
        (sent,) = server.openai_requests
        assert (sent["model"], sent["max_tokens"], sent["temperature"], sent["stream"]) == (
            "vision-1", 60, 0.15, False)
        text, image = sent["messages"][0]["content"]
        assert text == {"type": "text", "text": "Describe."}
        assert image == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aW1n"}}
        assert server.openai_headers[0]["Authorization"] == "Bearer sk-test"

    def test_text_only_and_no_limit(self, server):
        """A text-only call sends plain string content; no limit sends no ``max_tokens``."""
        openai(server).generate(request(image=None))
        (sent,) = server.openai_requests
        assert sent["messages"] == [{"role": "user", "content": "Describe."}]
        assert "max_tokens" not in sent
        assert "Authorization" not in server.openai_headers[0]

    def test_reasoning_model_parameters(self, server):
        """Refused ``max_tokens`` and ``temperature`` are renamed and dropped, then the call succeeds."""
        server.openai_refuse = {"max_tokens", "temperature"}
        server.openai_replies = [chat_reply("A cat.")]
        assert openai(server).generate(request(max_tokens=60)).text == "A cat."
        final = server.openai_requests[-1]
        assert final["max_completion_tokens"] == 60
        assert "max_tokens" not in final and "temperature" not in final
        assert len(server.openai_requests) == 3

    @pytest.mark.parametrize("message, text", [
        ({"content": [{"type": "text", "text": "A "}, {"type": "text", "text": "cat."}]}, "A cat."),
        ({"content": "", "reasoning_content": "A cat."}, "A cat."),
        ({"content": None, "reasoning": "A cat."}, "A cat."),
        ({}, ""),
    ])
    def test_message_forms(self, server, message, text):
        """Content parts are joined; empty content falls back to reasoning fields."""
        server.openai_replies = [{"choices": [{"message": message, "finish_reason": "stop"}]}]
        assert openai(server).generate(request()).text == text

    def test_length_finish(self, server):
        """``finish_reason: length`` is passed through as ``done_reason``."""
        server.openai_replies = [chat_reply("Cut", "length")]
        assert openai(server).generate(request()).done_reason == "length"

    @pytest.mark.parametrize("key, hint", [("sk-wrong", "check the API key"), (None, "no API key is set")])
    def test_auth_failure(self, server, key, hint):
        """401 is ``model_error`` with a hint, and the key itself never appears."""
        server.openai_status = 401
        with pytest.raises(ImageError, match=hint) as e:
            openai(server, api_key=key).generate(request())
        assert e.value.code == "model_error"
        assert "sk-wrong" not in str(e.value)

    def test_other_http_error(self, server):
        """Any other error status is ``model_error`` with the server's detail."""
        server.openai_status = 500
        with pytest.raises(ImageError, match="HTTP 500.*denied"):
            openai(server).generate(request())

    @pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": ["x"]}])
    def test_no_choices(self, server, body):
        """A reply without a usable choice is ``model_error``."""
        server.openai_replies = [body]
        with pytest.raises(ImageError, match="no choices") as e:
            openai(server).generate(request())
        assert e.value.code == "model_error"
