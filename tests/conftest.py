"""Shared test fixtures.

Provides in-memory test images and a local HTTP server that plays the image
host, a fake Ollama and a fake OpenAI-compatible API, so no test touches the
real network.
"""

from __future__ import annotations

import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

ENV_PREFIXES = ("ALT_", "OLLAMA_", "OPENAI_")


def make_image(fmt: str = "JPEG", size=(64, 48), mode: str = "RGB", color=(200, 30, 30)) -> bytes:
    """Encode a solid-colour test image in memory.

    Args:
        fmt: Pillow format name, e.g. ``"JPEG"``, ``"PNG"``, ``"WEBP"``.
        size: ``(width, height)`` in pixels.
        mode: Pillow colour mode. ``"RGBA"``/``"LA"`` get 50% alpha; ``"P"``
            uses palette index 1.
        color: RGB fill colour.

    Returns:
        The encoded image file bytes.
    """
    if mode in ("RGBA", "LA"):
        color = (*color[: len(mode) - 1], 128)
    img = Image.new(mode, size, color if mode != "P" else 1)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Run every test without the developer's own ``ALT_*``/``OLLAMA_*``/``OPENAI_*`` settings."""
    for name in list(os.environ):
        if name.startswith(ENV_PREFIXES):
            monkeypatch.delenv(name)


@pytest.fixture
def jpeg_bytes() -> bytes:
    """A small 64x48 red JPEG."""
    return make_image("JPEG")


def chat_reply(text, finish_reason="stop", **extra):
    """Build a fake OpenAI-compatible ``/chat/completions`` reply body.

    Args:
        text: The message ``content``.
        finish_reason: ``"stop"`` for a finished reply, ``"length"`` for a cut-off one.
        **extra: Fields to add to the message, e.g. ``reasoning_content``.

    Returns:
        The reply dict, with token usage of 30 prompt and 10 completion tokens.
    """
    return {"choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": text, **extra}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10}}


class FakeServer:
    """Local HTTP server acting as an image host, a fake Ollama and a fake OpenAI API.

    GET requests are answered from ``routes``. A POST to a path ending in
    ``/chat/completions`` is an OpenAI-compatible call: recorded in
    ``openai_requests`` (headers in ``openai_headers``) and answered with the
    next dict in ``openai_replies``. Any other POST is an Ollama
    ``/api/generate`` call, recorded in ``ollama_requests`` and answered from
    ``ollama_replies``. Either queue gives an empty reply once it runs out.
    Use it as a context manager to start and stop the server thread.

    Attributes:
        routes: Path -> ``(status, content_type, body)``, or
            ``(status, content_type, body, headers)``, for GET requests.
        ollama_replies: Queue of JSON bodies to return to POST requests.
        ollama_requests: Every POST body received, in order.
        reject_think: Answer HTTP 400 to any request that sets ``think``, like
            Ollama builds that don't support the option.
        openai_replies: Queue of JSON bodies for ``/chat/completions``.
        openai_requests: Every ``/chat/completions`` body received, in order.
        openai_headers: The request headers of each of those calls.
        openai_refuse: Parameter names answered with HTTP 400 "Unsupported
            parameter", like OpenAI's reasoning models do for ``max_tokens``.
        openai_status: If set, every ``/chat/completions`` call gets this HTTP status.
    """

    def __init__(self):
        """Bind to a free port on 127.0.0.1 (not started yet)."""
        self.routes: dict[str, tuple[int, str, bytes]] = {}
        self.ollama_replies: list[dict] = []
        self.ollama_requests: list[dict] = []
        self.reject_think = False
        self.openai_replies: list[dict] = []
        self.openai_requests: list[dict] = []
        self.openai_headers: list[dict] = []
        self.openai_refuse: set[str] = set()
        self.openai_status: int | None = None
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        # A short poll interval: shutdown() waits up to one interval, 0.5 s by default.
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01},
                                        daemon=True)

    @property
    def base(self) -> str:
        """The server's base URL, e.g. ``http://127.0.0.1:41234``."""
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def url(self, path: str) -> str:
        """Absolute URL for ``path`` on this server."""
        return self.base + path

    def _handler(server_self):  # noqa: N805 — closes over the FakeServer
        """Build the request handler class, bound to this FakeServer's state."""
        class Handler(BaseHTTPRequestHandler):
            """Routes GETs to ``routes`` and POSTs to the fake Ollama queue."""

            def log_message(self, *a):
                """Silence the default per-request logging to stderr."""

            def do_GET(self):
                """Serve a registered route, or 404."""
                status, ctype, body, *extra = server_self.routes.get(
                    self.path, (404, "text/plain", b"not found")
                )
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                for name, value in (extra[0] if extra else {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                """Record the JSON body and answer as Ollama or the OpenAI API, by path."""
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length))
                if self.path.endswith("/chat/completions"):
                    self._openai(req)
                    return
                server_self.ollama_requests.append(req)
                if server_self.reject_think and "think" in req:
                    self._json(400, {"error": "invalid option: think"})
                    return
                self._json(200, server_self.ollama_replies.pop(0) if server_self.ollama_replies
                           else {"response": "", "done_reason": "stop"})

            def _openai(self, req):
                """Answer one ``/chat/completions`` call."""
                server_self.openai_requests.append(req)
                server_self.openai_headers.append(dict(self.headers))
                refused = next((p for p in sorted(server_self.openai_refuse) if p in req), None)
                if server_self.openai_status:
                    self._json(server_self.openai_status, {"error": {"message": "denied"}})
                elif refused:
                    self._json(400, {"error": {"message": f"Unsupported parameter: '{refused}' is not "
                                                          "supported with this model."}})
                else:
                    self._json(200, server_self.openai_replies.pop(0) if server_self.openai_replies
                               else chat_reply(""))

            def _json(self, status, payload):
                """Send ``payload`` as a JSON response with ``status``."""
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def __enter__(self):
        """Start serving in a background thread."""
        self._thread.start()
        return self

    def __exit__(self, *exc):
        """Stop the server and close its socket."""
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def server():
    """A running FakeServer with standard routes.

    Routes: ``/photo.jpg`` (2000x1000 JPEG), ``/photo.png`` (RGBA PNG),
    ``/media/12345`` (JPEG, no extension, octet-stream type), ``/broken.jpg``
    (HTML body) and ``/empty.jpg`` (empty body). Anything else is a 404.
    """
    with FakeServer() as srv:
        srv.routes["/photo.jpg"] = (200, "image/jpeg", make_image("JPEG", (2000, 1000)))
        srv.routes["/photo.png"] = (200, "image/png", make_image("PNG", mode="RGBA"))
        srv.routes["/media/12345"] = (200, "application/octet-stream", make_image("JPEG"))
        srv.routes["/broken.jpg"] = (200, "text/html", b"<html>error page</html>")
        srv.routes["/empty.jpg"] = (200, "image/jpeg", b"")
        yield srv
