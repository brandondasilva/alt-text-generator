"""End-to-end runs of the pipeline for every source type, against the local fake servers."""

import base64
import json

import pytest

from alt_text_generator import __version__
from alt_text_generator.cli import main
from alt_text_generator.imaging import optional_decoder_exts
from conftest import make_image

OUTPUT_KEYS = {
    "success", "alt_text", "char_count", "max_chars", "over_limit", "complete", "warning",
    "error", "error_code", "source_url", "source_type", "model", "version", "image", "ollama", "attempts",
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
        "timeout", "fetch_timeout", "max_mb", "keep_alive", "host", "model",
        "block_private_urls", "block_local_files", "allow_unicode", "dry_run",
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
    assert second["options"]["num_ctx"] == 8192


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
    """Input with an unsupported URL scheme is ``invalid_url``."""
    out = main(["ftp://x.test/a.jpg"])
    assert out["success"] is False
    assert out["error_code"] == "invalid_url"
    assert out["source_type"] is None


def run_source(server, source, *flags):
    """Run the pipeline on any source string, using the fake server as the Ollama host."""
    return main([source, "--host", server.base, "--model", "test-model", *flags])


def test_local_file(server, tmp_path):
    """A local path is read and reported as a ``file`` source at its absolute path."""
    path = tmp_path / "photo.png"
    path.write_bytes(make_image("PNG", (300, 200)))
    server.ollama_replies = [reply("A red rectangle.")]
    out = run_source(server, str(path))
    assert out["success"] is True
    assert out["alt_text"] == "A red rectangle."
    assert (out["source_type"], out["source_url"]) == ("file", str(path))
    assert out["image"]["content_type"] == "image/png"
    assert out["image"]["declared_ext"] == "png"
    assert "read" in out["timings_ms"] and "download" not in out["timings_ms"]
    assert "images" in server.ollama_requests[0]


def test_relative_path_and_file_url(server, tmp_path, monkeypatch):
    """Relative paths and ``file://`` URLs both resolve to the same absolute path."""
    (tmp_path / "a.jpg").write_bytes(make_image("JPEG"))
    monkeypatch.chdir(tmp_path)
    assert run_source(server, "a.jpg", "--dry-run")["source_url"] == str(tmp_path / "a.jpg")
    out = run_source(server, (tmp_path / "a.jpg").as_uri(), "--dry-run")
    assert (out["success"], out["source_type"], out["source_url"]) == (True, "file", str(tmp_path / "a.jpg"))


def test_json_payload_path(server, tmp_path):
    """A JSON payload can name a local file with ``path``."""
    path = tmp_path / "a.jpg"
    path.write_bytes(make_image("JPEG"))
    out = main([f'{{"path": "{path}", "dry_run": true}}'])
    assert (out["success"], out["source_type"]) == (True, "file")


def test_data_url(server):
    """A ``data:`` URL is decoded and reported with no ``source_url``."""
    url = "data:image/png;base64," + base64.b64encode(make_image("PNG")).decode()
    server.ollama_replies = [reply("A red square.")]
    out = run_source(server, url)
    assert out["success"] is True
    assert (out["source_type"], out["source_url"]) == ("data", None)
    assert out["image"]["content_type"] == "image/png"


def test_file_extension_mismatch_trusts_bytes(server, tmp_path):
    """A PNG saved as ``.jpg`` still works: the signature check decides the format."""
    path = tmp_path / "really-a-png.jpg"
    path.write_bytes(make_image("PNG"))
    out = run_source(server, str(path), "--dry-run")
    assert out["success"] is True
    assert out["image"]["source_format"] == "PNG"


@pytest.mark.parametrize("case, code", [
    ("missing", "file_not_found"),
    ("directory", "file_unreadable"),
    ("html_named_jpg", "not_an_image"),
])
def test_file_failures(server, tmp_path, case, code):
    """File problems come back as error codes, with the source still reported."""
    path = {"missing": tmp_path / "missing.jpg", "directory": tmp_path,
            "html_named_jpg": tmp_path / "page.jpg"}[case]
    if case == "html_named_jpg":
        path.write_text("<html>")
    out = run_source(server, str(path))
    assert (out["success"], out["error_code"]) == (False, code)
    assert (out["source_type"], out["source_url"]) == ("file", str(path))


@pytest.mark.parametrize("source, source_type, reported", [
    ("https://x.test/a.svg", "url", "https://x.test/a.svg"),
    ("{tmp}/clip.mp4", "file", "{tmp}/clip.mp4"),
    ("data:text/html,hi", "data", None),
])
def test_rejected_type_still_reports_source(server, tmp_path, source, source_type, reported):
    """A type rejected before loading still reports which source was asked for."""
    out = run_source(server, source.format(tmp=tmp_path))
    assert out["error_code"] == "unsupported_type"
    assert out["source_type"] == source_type
    assert out["source_url"] == (reported and reported.format(tmp=tmp_path))


def test_not_an_image_message_names_source(server, tmp_path):
    """The not-an-image error says what kind of source held the bad bytes."""
    path = tmp_path / "page.jpg"
    path.write_text("<html>")
    assert run_source(server, str(path))["error"].startswith("file contents are not a recognised image")


def test_raw_bytes_from_stdin(server, monkeypatch):
    """Image bytes piped to stdin are a ``bytes`` source with no ``source_url``."""
    monkeypatch.setattr("alt_text_generator.pipeline.read_payload", lambda cap: make_image("GIF"))
    out = main(["--dry-run"])
    assert out["success"] is True
    assert (out["source_type"], out["source_url"]) == ("bytes", None)
    assert out["image"]["source_format"] == "GIF"
    assert out["image"]["declared_ext"] is None


# ------------------------------------------------------- settings and fixes -----

def test_bad_environment_is_reported_not_raised(server, monkeypatch):
    """A malformed environment variable becomes ``invalid_config`` in the result."""
    monkeypatch.setenv("ALT_TIMEOUT", "soon")
    out = run(server, "/photo.jpg")
    assert (out["success"], out["error_code"]) == (False, "invalid_config")
    assert "ALT_TIMEOUT" in out["error"]


def test_environment_max_chars_applies(server, monkeypatch):
    """``ALT_MAX_CHARS`` is honoured (it used to be ignored)."""
    monkeypatch.setenv("ALT_MAX_CHARS", "60")
    server.ollama_replies = [reply("Short.")]
    out = run(server, "/photo.jpg")
    assert out["max_chars"] == 60
    assert "60 characters or fewer" in server.ollama_requests[0]["prompt"]


def test_explicit_num_predict_honoured_with_max_chars(server):
    """``--num-predict`` is used even when a character limit is set (it used to be overridden)."""
    server.ollama_replies = [reply("Short.")]
    out = run(server, "/photo.jpg", "--max-chars", "100", "--num-predict", "300")
    assert server.ollama_requests[0]["options"]["num_predict"] == 300
    assert out["effective_options"]["num_predict"] == 300


def test_host_without_scheme(server):
    """A host written as ``127.0.0.1:port`` (no ``http://``) works."""
    server.ollama_replies = [reply("A red rectangle.")]
    out = main([server.url("/photo.jpg"), "--host", server.base.removeprefix("http://")])
    assert out["success"] is True
    assert out["effective_options"]["host"] == server.base


def test_think_option_dropped_for_older_ollama(server):
    """If Ollama rejects ``think``, the call is retried once without it."""
    server.reject_think = True
    server.ollama_replies = [reply("A red rectangle.")]
    out = run(server, "/photo.jpg")
    assert out["success"] is True
    first, second = server.ollama_requests
    assert "think" in first and "think" not in second


def test_max_mb_option(server):
    """``--max-mb`` sets the size cap per request."""
    server.routes["/big.jpg"] = (200, "image/jpeg", b"\xff\xd8\xff" + b"0" * 200_000)
    out = run(server, "/big.jpg", "--max-mb", "0.1")
    assert (out["error_code"], out["effective_options"]["max_mb"]) == ("too_large", 0.1)


def test_detected_format_checked_against_allowlist(server, tmp_path, monkeypatch):
    """A file named ``.jpg`` that is really a PNG is refused when PNG isn't allowed."""
    monkeypatch.setenv("ALT_ALLOWED_EXT", "jpg")
    path = tmp_path / "fake.jpg"
    path.write_bytes(make_image("PNG"))
    out = run_source(server, str(path), "--dry-run")
    assert out["error_code"] == "unsupported_type"
    assert out["error"] == "actual format 'png' is not in the allowed formats"
    (tmp_path / "real.jpg").write_bytes(make_image("JPEG"))
    assert run_source(server, str(tmp_path / "real.jpg"), "--dry-run")["success"] is True


@pytest.mark.skipif("heic" not in optional_decoder_exts(), reason="pillow-heif not installed")
def test_heic_file(server, tmp_path):
    """With pillow-heif installed, an iPhone-style HEIC file works end to end."""
    path = tmp_path / "IMG_0001.HEIC"
    path.write_bytes(make_image("HEIF", (400, 300)))
    server.ollama_replies = [reply("A red rectangle.")]
    out = run_source(server, str(path))
    assert out["success"] is True
    assert out["image"]["source_format"] == "HEIF"


# ------------------------------------------------------------- security -----

def test_block_local_files(server, tmp_path):
    """``--block-local-files`` refuses paths but still reports what was asked for."""
    path = tmp_path / "a.jpg"
    path.write_bytes(make_image("JPEG"))
    out = run_source(server, str(path), "--block-local-files")
    assert (out["error_code"], out["source_type"], out["source_url"]) == ("blocked", "file", str(path))


def test_block_local_files_from_environment(server, tmp_path, monkeypatch):
    """``ALT_BLOCK_LOCAL_FILES=1`` has the same effect, and a payload can't undo it."""
    monkeypatch.setenv("ALT_BLOCK_LOCAL_FILES", "1")
    path = tmp_path / "a.jpg"
    path.write_bytes(make_image("JPEG"))
    out = main([f'{{"path": "{path}", "block_local_files": false}}'])
    assert out["error_code"] == "blocked"
    assert out["effective_options"]["block_local_files"] is True


def test_block_private_urls(server):
    """``--block-private-urls`` refuses the (loopback) test server."""
    out = run(server, "/photo.jpg", "--block-private-urls")
    assert (out["success"], out["error_code"]) == (False, "blocked")
    assert out["source_url"] == server.url("/photo.jpg")


def test_block_private_urls_leaves_data_and_bytes_alone(server):
    """Blocking only affects downloads: ``data:`` URLs still work."""
    url = "data:image/png;base64," + base64.b64encode(make_image("PNG")).decode()
    assert run_source(server, url, "--block-private-urls", "--dry-run")["success"] is True


def test_payload_cannot_change_host_while_blocking(server, monkeypatch):
    """With private URLs blocked, a payload's ``host`` is refused."""
    monkeypatch.setenv("ALT_BLOCK_PRIVATE_URLS", "true")
    out = main(['{"url": "https://x.test/a.jpg", "host": "http://169.254.169.254"}'])
    assert out["error_code"] == "blocked"
    assert "host" in out["error"]


# -------------------------------------------------------------- ASCII output -----

UNICODE_REPLY = "A barista\u2019s \u201cflat white\u201d \u2014 served in a caf\u00e9\u2026"


def test_alt_text_is_ascii_by_default(server):
    """Smart punctuation and accents from the model become plain ASCII."""
    server.ollama_replies = [reply(UNICODE_REPLY)]
    out = run(server, "/photo.jpg")
    assert out["alt_text"] == 'A barista\'s "flat white" - served in a cafe.'
    assert out["char_count"] == len(out["alt_text"])
    assert "plain ASCII" in server.ollama_requests[0]["prompt"]
    assert out["effective_options"]["allow_unicode"] is False


def test_every_output_field_is_ascii(server, tmp_path):
    """No field of the result, errors and warnings included, contains non-ASCII text."""
    long = "A very long caf\u00e9 description \u2014 that never fits the budget at all."
    server.ollama_replies = [reply(long)] * 3
    out = run(server, "/photo.jpg", "--max-chars", "20")
    assert out["warning"]
    assert json.dumps(out, ensure_ascii=False).isascii()
    failed = run_source(server, str(tmp_path / "missing.jpg"))
    assert json.dumps(failed, ensure_ascii=False).isascii()


def test_condense_prompt_also_asks_for_ascii(server):
    """The rewrite pass carries the same ASCII instruction."""
    server.ollama_replies = [reply("A very long description that does not fit in forty characters."),
                             reply("Short.")]
    run(server, "/photo.jpg", "--max-chars", "40")
    assert "plain ASCII" in server.ollama_requests[1]["prompt"]


@pytest.mark.parametrize("how", ["flag", "payload", "env"])
def test_allow_unicode(server, monkeypatch, how):
    """``--allow-unicode``, ``"allow_unicode": true`` or ``ALT_ALLOW_UNICODE=1`` keep the text as written."""
    server.ollama_replies = [reply(UNICODE_REPLY)]
    if how == "flag":
        out = run(server, "/photo.jpg", "--allow-unicode")
    elif how == "payload":
        out = main([f'{{"url": "{server.url("/photo.jpg")}", "allow_unicode": true}}',
                    "--host", server.base])
    else:
        monkeypatch.setenv("ALT_ALLOW_UNICODE", "1")
        out = run(server, "/photo.jpg")
    # curly double quotes were always straightened; everything else stays as written
    assert out["alt_text"] == 'A barista\u2019s "flat white" \u2014 served in a caf\u00e9.'
    assert out["effective_options"]["allow_unicode"] is True
    assert "plain ASCII" not in server.ollama_requests[0]["prompt"]


def test_stdout_json_is_ascii_even_with_unicode_allowed(server):
    """The printed JSON escapes non-ASCII characters, so stdout itself is always ASCII."""
    server.ollama_replies = [reply(UNICODE_REPLY)]
    printed = json.dumps(run(server, "/photo.jpg", "--allow-unicode"))
    assert printed.isascii()
    assert json.loads(printed)["alt_text"].endswith("caf\u00e9.")
