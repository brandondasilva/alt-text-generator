"""End-to-end runs of the pipeline against the local fake image host + fake Ollama."""

import base64

import pytest

from alt_text_generator import __version__
from alt_text_generator.cli import main
from alt_text_generator.config import ENV

OUTPUT_KEYS = {
    "success", "alt_text", "char_count", "max_chars", "over_limit", "complete", "warning",
    "error", "error_code", "source_url", "model", "version", "image", "ollama", "attempts",
    "effective_options", "timings_ms",
}


def reply(text, done_reason="stop", **extra):
    """Build a fake Ollama ``/api/generate`` reply body.

    Args:
        text: The ``response`` text.
        done_reason: ``"stop"`` for a finished reply, ``"length"`` for a cut-off one.
        **extra: Additional fields to include, e.g. ``thinking``.

    Returns:
        The reply dict, with a 2 ms ``total_duration``.
    """
    return {"response": text, "done_reason": done_reason, "eval_count": 10,
            "total_duration": 2_000_000, **extra}


def run(server, path, *flags):
    """Run the pipeline on ``path`` from the fake server, using it as the Ollama host."""
    return main([server.url(path), "--host", server.base, "--model", "test-model", *flags])


def test_output_shape_is_stable(server):
    """The JSON keys callers depend on are exactly the same as before."""
    server.ollama_replies = [reply("A red rectangle.")]
    out = run(server, "/photo.jpg")
    assert set(out) == OUTPUT_KEYS
    assert set(out["effective_options"]) == {
        "max_chars", "context", "attempts", "max_edge", "num_ctx", "num_predict",
        "timeout", "keep_alive", "host", "model", "dry_run",
    }
    assert set(out["attempts"][0]) == {
        "attempt", "kind", "chars", "fit", "done_reason", "eval_count", "total_duration_ms",
    }
    assert out["version"] == __version__


def test_success(server):
    """A normal run fills every result field and sends the expected request."""
    server.ollama_replies = [reply("A red rectangle on a plain background")]
    out = run(server, "/photo.jpg", "--max-edge", "500")
    assert out["success"] is True
    assert out["alt_text"] == "A red rectangle on a plain background."
    assert out["char_count"] == len(out["alt_text"])
    assert out["complete"] is True
    assert out["error"] is None and out["warning"] is None
    assert out["model"] == "test-model"
    assert out["source_url"] == server.url("/photo.jpg")
    assert out["image"]["width"] == 500 and out["image"]["resized"] is True
    assert out["image"]["content_type"] == "image/jpeg"
    assert out["image"]["declared_ext"] == "jpg"
    assert out["ollama"]["total_duration_ms"] == 2
    assert {"download", "resize", "model", "total"} <= set(out["timings_ms"])

    (req,) = server.ollama_requests
    assert req["model"] == "test-model"
    assert req["stream"] is False and req["think"] is False
    assert req["options"]["num_predict"] == -1
    assert base64.b64decode(req["images"][0])[:3] == b"\xff\xd8\xff"
    assert "two or three complete sentences" in req["prompt"]


def test_context_hint_in_prompt(server):
    """``--context`` adds a hint line to the prompt."""
    server.ollama_replies = [reply("A stage.")]
    run(server, "/photo.jpg", "--context", "concert photography")
    assert "- Context hint: concert photography." in server.ollama_requests[0]["prompt"]


def test_json_payload_options(server):
    """Options inside a JSON payload are applied."""
    server.ollama_replies = [reply("Short.")]
    payload = f'{{"url": "{server.url("/photo.jpg")}", "max_chars": 125, "context": "gig"}}'
    out = main([payload, "--host", server.base])
    assert out["success"] is True
    assert out["max_chars"] == 125
    assert out["effective_options"]["context"] == "gig"


def test_condense_until_it_fits(server):
    """An over-long first reply triggers a text-only condense pass."""
    long = "A very long description of a red rectangle that goes on and on and on."
    server.ollama_replies = [reply(long), reply("A red rectangle.")]
    out = run(server, "/photo.jpg", "--max-chars", "40")
    assert out["success"] is True
    assert out["alt_text"] == "A red rectangle."
    assert [a["kind"] for a in out["attempts"]] == ["generate", "condense"]
    assert [a["fit"] for a in out["attempts"]] == [False, True]

    first, second = server.ollama_requests
    assert "40 characters or fewer" in first["prompt"]
    assert first["options"]["num_predict"] == 48
    assert "images" not in second                      # condense is text-only
    assert long in second["prompt"]
    assert second["options"]["temperature"] == 0.15
    assert second["options"]["num_ctx"] == max(2048, ENV["num_ctx"])


def test_over_limit_is_returned_whole(server):
    """If nothing fits, the full text is returned with ``over_limit`` and a warning."""
    long = "A very long description that never fits the budget at all, no matter what."
    server.ollama_replies = [reply(long)] * 3
    out = run(server, "/photo.jpg", "--max-chars", "20", "--attempts", "3")
    assert out["success"] is True
    assert out["over_limit"] is True
    assert out["alt_text"] == long                     # never truncated
    assert len(out["attempts"]) == 3
    assert "did not fit the 20-char budget" in out["warning"]


def test_no_limit_retry_doubles_context(server):
    """With no limit, a cut-off reply is retried with double ``num_ctx``."""
    server.ollama_replies = [reply("Cut off", "length"), reply("Finished description.")]
    out = run(server, "/photo.jpg", "--num-ctx", "2048")
    assert out["alt_text"] == "Finished description."
    assert [r["options"]["num_ctx"] for r in server.ollama_requests] == [2048, 4096]
    assert all("images" in r for r in server.ollama_requests)


def test_context_limit_warning(server):
    """A reply that never finishes is returned with ``complete: false`` and a warning."""
    server.ollama_replies = [reply("Cut off", "length")]
    out = run(server, "/photo.jpg", "--attempts", "1")
    assert out["success"] is True
    assert out["complete"] is False
    assert "context limit" in out["warning"]


def test_thinking_field_fallback(server):
    """An empty ``response`` falls back to the ``thinking`` field."""
    server.ollama_replies = [{"response": "", "thinking": "A blue sky.", "done_reason": "stop"}]
    assert run(server, "/photo.jpg")["alt_text"] == "A blue sky."


def test_empty_response(server):
    """No usable text after all attempts is ``empty_response``."""
    server.ollama_replies = [reply("")] * 3
    out = run(server, "/photo.jpg")
    assert out["success"] is False
    assert out["error_code"] == "empty_response"


def test_dry_run_skips_model(server):
    """Dry run downloads and resizes but never calls the model."""
    out = run(server, "/photo.png", "--dry-run")
    assert out["success"] is True
    assert out["alt_text"] == ""
    assert out["image"]["source_format"] == "PNG"
    assert out["effective_options"]["dry_run"] is True
    assert server.ollama_requests == []


def test_extensionless_url_sniffed(server):
    """A URL with no extension is accepted once its bytes prove it's an image."""
    out = run(server, "/media/12345", "--dry-run")
    assert out["success"] is True
    assert out["image"]["declared_ext"] is None
    assert out["image"]["content_type"] == "application/octet-stream"


@pytest.mark.parametrize("path, code", [
    ("/broken.jpg", "not_an_image"),
    ("/missing.jpg", "download_failed"),
    ("/clip.mp4", "unsupported_type"),
])
def test_failures_are_reported_not_raised(server, path, code):
    """Download and type failures come back as error codes, not exceptions."""
    out = run(server, path)
    assert out["success"] is False
    assert out["error_code"] == code
    assert out["error"]
    assert "total" in out["timings_ms"]


def test_model_unreachable(server):
    """An unreachable Ollama host is ``model_error``."""
    out = main([server.url("/photo.jpg"), "--host", "http://127.0.0.1:9", "--timeout", "5"])
    assert out["success"] is False
    assert out["error_code"] == "model_error"


def test_invalid_input(server):
    """Input that isn't a URL is ``invalid_url``."""
    out = main(["not a url"])
    assert out["success"] is False
    assert out["error_code"] == "invalid_url"
