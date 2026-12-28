"""Tests for redirect limits and private-network blocking (``network`` module)."""

import socket

import pytest

from alt_text_generator import network
from alt_text_generator.errors import ImageError
from alt_text_generator.network import guarded_create_connection, is_public_address
from alt_text_generator.sources import fetch_image


@pytest.mark.parametrize("address, public", [
    ("8.8.8.8", True),
    ("2606:4700:4700::1111", True),
    ("10.1.2.3", False),
    ("172.16.0.1", False),
    ("192.168.1.1", False),
    ("127.0.0.1", False),
    ("169.254.169.254", False),          # cloud metadata service
    ("100.64.0.1", False),               # carrier-grade NAT
    ("0.0.0.0", False),
    ("224.0.0.1", False),                # multicast
    ("::1", False),
    ("fe80::1%eth0", False),             # link-local with zone
    ("fd00::1", False),                  # unique local
    ("::ffff:10.0.0.1", False),          # IPv4-mapped private
    ("::ffff:8.8.8.8", True),            # IPv4-mapped public
])
def test_is_public_address(address, public):
    """Only globally routable unicast addresses count as public."""
    assert is_public_address(address) is public


def fake_resolver(*addresses):
    """Build a ``getaddrinfo`` replacement that resolves every host to ``addresses``."""
    def getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 (a, port)) for a in addresses]
    return getaddrinfo


class TestGuardedCreateConnection:
    """``guarded_create_connection``: checking every resolved address before connecting."""

    def test_private_refused(self, monkeypatch):
        """A host resolving to a private address is ``blocked`` without connecting."""
        monkeypatch.setattr(socket, "getaddrinfo", fake_resolver("10.0.0.7"))
        monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("connected"))
        with pytest.raises(ImageError, match="10.0.0.7") as e:
            guarded_create_connection(("intranet.example", 80))
        assert e.value.code == "blocked"

    def test_mixed_answers_refused(self, monkeypatch):
        """One private address among public ones is enough to refuse (rebinding defence)."""
        monkeypatch.setattr(socket, "getaddrinfo", fake_resolver("93.184.216.34", "127.0.0.1"))
        with pytest.raises(ImageError):
            guarded_create_connection(("mixed.example", 80))

    def test_connects_to_the_checked_address(self, monkeypatch):
        """The socket is opened to the resolved IP, not by resolving the name again."""
        monkeypatch.setattr(socket, "getaddrinfo", fake_resolver("93.184.216.34"))
        calls = []
        monkeypatch.setattr(socket, "create_connection", lambda addr, *a, **k: calls.append(addr) or "sock")
        assert guarded_create_connection(("example.com", 443), 5) == "sock"
        assert calls == [("93.184.216.34", 443)]

    def test_tries_next_address_on_failure(self, monkeypatch):
        """If one checked address refuses the connection, the next is tried."""
        monkeypatch.setattr(socket, "getaddrinfo", fake_resolver("93.184.216.34", "93.184.216.35"))

        def connect(addr, *a, **k):
            if addr[0].endswith("34"):
                raise ConnectionRefusedError()
            return "sock"
        monkeypatch.setattr(socket, "create_connection", connect)
        assert guarded_create_connection(("example.com", 80)) == "sock"


class TestFetchWithBlocking:
    """``fetch_image`` end to end against the local fake server."""

    def test_loopback_blocked(self, server):
        """The local test server is itself a private address, so it is refused."""
        with pytest.raises(ImageError) as e:
            fetch_image(server.url("/photo.jpg"), 10**7, block_private=True)
        assert e.value.code == "blocked"

    def test_loopback_allowed_by_default(self, server):
        """Without blocking, local URLs work as before."""
        assert fetch_image(server.url("/photo.jpg"), 10**7)[0][:3] == b"\xff\xd8\xff"

    def test_redirect_to_private_blocked(self, server, monkeypatch):
        """A redirect is checked again: a "public" host redirecting inward is refused."""
        port = server.base.rsplit(":", 1)[1]
        server.routes["/hop"] = (302, "text/plain", b"", {"Location": f"http://127.0.0.2:{port}/photo.jpg"})
        monkeypatch.setattr(network, "is_public_address", lambda ip: ip == "127.0.0.1")
        with pytest.raises(ImageError, match="127.0.0.2") as e:
            fetch_image(server.url("/hop"), 10**7, block_private=True)
        assert e.value.code == "blocked"

    def test_redirect_followed_when_allowed(self, server):
        """Ordinary http redirects are still followed."""
        server.routes["/hop"] = (302, "text/plain", b"", {"Location": "/photo.jpg"})
        _, _, final_url = fetch_image(server.url("/hop"), 10**7)
        assert final_url == server.url("/photo.jpg")

    def test_redirect_to_ftp_refused(self, server):
        """Redirects may only lead to http(s), whether or not blocking is on.

        Python's standard handler would follow ``ftp://``, so this one matters.
        """
        server.routes["/hop"] = (302, "text/plain", b"", {"Location": "ftp://example.com/a.jpg"})
        with pytest.raises(ImageError, match="non-http") as e:
            fetch_image(server.url("/hop"), 10**7)
        assert e.value.code == "blocked"

    def test_redirect_to_file_refused(self, server):
        """A ``file://`` redirect is refused too (by Python itself, before our check)."""
        server.routes["/hop"] = (302, "text/plain", b"", {"Location": "file:///etc/passwd"})
        with pytest.raises(ImageError, match="not allowed") as e:
            fetch_image(server.url("/hop"), 10**7)
        assert e.value.code == "download_failed"
