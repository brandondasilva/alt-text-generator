"""Shared fixtures: in-memory test images and a local HTTP server that plays both
the image host and a fake Ollama. Nothing here touches the real network."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image


def make_image(fmt: str = "JPEG", size=(64, 48), mode: str = "RGB", color=(200, 30, 30)) -> bytes:
    if mode in ("RGBA", "LA"):
        color = (*color[: len(mode) - 1], 128)
    img = Image.new(mode, size, color if mode != "P" else 1)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def jpeg_bytes() -> bytes:
    return make_image("JPEG")


class FakeServer:
    """Serves fixed routes and records every /api/generate request body."""

    def __init__(self):
        self.routes: dict[str, tuple[int, str, bytes]] = {}
        self.ollama_replies: list[dict] = []
        self.ollama_requests: list[dict] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def url(self, path: str) -> str:
        return self.base + path

    def _handler(server_self):  # noqa: N805 — closes over the FakeServer
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                status, ctype, body = server_self.routes.get(
                    self.path, (404, "text/plain", b"not found")
                )
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length))
                server_self.ollama_requests.append(req)
                reply = (server_self.ollama_replies.pop(0) if server_self.ollama_replies
                         else {"response": "", "done_reason": "stop"})
                body = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def server():
    with FakeServer() as srv:
        srv.routes["/photo.jpg"] = (200, "image/jpeg", make_image("JPEG", (2000, 1000)))
        srv.routes["/photo.png"] = (200, "image/png", make_image("PNG", mode="RGBA"))
        srv.routes["/media/12345"] = (200, "application/octet-stream", make_image("JPEG"))
        srv.routes["/broken.jpg"] = (200, "text/html", b"<html>error page</html>")
        srv.routes["/empty.jpg"] = (200, "image/jpeg", b"")
        yield srv
