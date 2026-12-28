"""HTTP opener for image downloads, with optional blocking of private networks.

Every image download goes through ``build_opener``. Two protections apply:

* Redirects may only lead to http or https URLs. Python's default redirect
  handling also follows ``ftp://``, which would bypass the checks below.
* With ``block_private=True``, every connection, including each redirect hop, is
  checked at connect time. The host name is resolved, every address it resolves
  to must be public, and the socket connects to one of those checked addresses.
  Because the address that was checked is the address that gets used, a DNS
  answer that changes between the check and the connection (DNS rebinding)
  can't slip past it. Proxies from the environment are not used in this mode,
  since the proxy would make the connection on our behalf.

Use blocking when the image URL comes from someone you don't fully trust (a
webhook, a form, a public bot), so they can't make this tool fetch from your
internal network, such as routers, admin panels or cloud metadata services.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.parse
import urllib.request

from .errors import ImageError


def is_public_address(address: str) -> bool:
    """Decide whether an IP address is on the public internet.

    Private ranges (10/8, 172.16/12, 192.168/16, fc00::/7), loopback,
    link-local (including 169.254.169.254, the cloud metadata address),
    carrier-grade NAT (100.64/10), multicast, reserved and unspecified addresses
    are all not public. IPv4 addresses embedded in IPv6 (``::ffff:10.0.0.1``)
    are judged as the IPv4 address they contain.

    Args:
        address: An IPv4 or IPv6 address string. An IPv6 zone (``%eth0``) is ignored.

    Returns:
        ``True`` only for globally routable unicast addresses.
    """
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def guarded_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None,
                              *args, **kwargs):
    """Open a TCP connection like ``socket.create_connection``, but only to public addresses.

    The host is resolved once. If any address it resolves to is not public,
    the connection is refused; otherwise each checked address is tried in turn.

    Args:
        address: ``(host, port)`` to connect to.
        timeout: Socket timeout, as for ``socket.create_connection``.
        source_address: Local ``(host, port)`` to bind, or ``None``.
        *args: Passed through to ``socket.create_connection``.
        **kwargs: Passed through to ``socket.create_connection``.

    Returns:
        The connected socket.

    Raises:
        ImageError: ``blocked`` if the host resolves to a non-public address.
        OSError: If resolution or every connection attempt fails.
    """
    host, port = address[0], address[1]
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = []
    for *_, sockaddr in infos:
        ip = sockaddr[0]
        if not is_public_address(ip):
            raise ImageError(
                "blocked",
                f"'{host}' resolves to non-public address {ip}; "
                "private network URLs are blocked (ALT_BLOCK_PRIVATE_URLS)",
            )
        if ip not in addresses:
            addresses.append(ip)

    last_error: OSError | None = None
    for ip in addresses:
        try:
            return socket.create_connection((ip, port), timeout, source_address, *args, **kwargs)
        except OSError as exc:
            last_error = exc
    raise last_error or OSError(f"could not resolve {host}")


class _HttpOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follows redirects only when they lead to another http(s) URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Refuse redirects to any scheme other than http or https.

        Args:
            req: The request being redirected.
            fp: The response body.
            code: The HTTP status code.
            msg: The HTTP reason phrase.
            headers: The response headers.
            newurl: The redirect target.

        Returns:
            The follow-up request, as built by the standard handler.

        Raises:
            ImageError: ``blocked`` if the target scheme isn't http or https.
        """
        scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        if scheme not in ("http", "https"):
            raise ImageError("blocked", f"redirect to a non-http(s) URL refused: {newurl[:120]}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _GuardMixin:
    """Makes an HTTP(S) handler's connections use ``guarded_create_connection``."""

    def do_open(self, http_class, req, **http_conn_args):
        """Open the request with connections that only reach public addresses.

        Args:
            http_class: The ``http.client`` connection class the handler uses.
            req: The request to open.
            **http_conn_args: Extra connection arguments from the handler.

        Returns:
            The response, as from the standard handler.
        """
        def guarded_connection(*args, **kwargs):
            conn = http_class(*args, **kwargs)
            conn._create_connection = guarded_create_connection
            return conn

        return super().do_open(guarded_connection, req, **http_conn_args)


class _GuardedHTTPHandler(_GuardMixin, urllib.request.HTTPHandler):
    """HTTP handler whose connections only reach public addresses."""


class _GuardedHTTPSHandler(_GuardMixin, urllib.request.HTTPSHandler):
    """HTTPS handler whose connections only reach public addresses."""


def build_opener(*, block_private: bool = False) -> urllib.request.OpenerDirector:
    """Build the URL opener used for image downloads.

    Args:
        block_private: Refuse connections to non-public addresses, and ignore
            proxy settings from the environment.

    Returns:
        An opener that follows only http(s) redirects, guarded if requested.
    """
    if not block_private:
        return urllib.request.build_opener(_HttpOnlyRedirectHandler)
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _HttpOnlyRedirectHandler,
        _GuardedHTTPHandler,
        _GuardedHTTPSHandler,
    )
