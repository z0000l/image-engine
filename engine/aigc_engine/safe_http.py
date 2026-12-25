"""HTTPS requests that only reach public addresses.

Picture URLs come from wikis and search engines, so every request is checked:
https only, no credentials in the URL, no proxy, and the host is resolved right before connecting; any address that is
not public (loopback, private, link-local, CGNAT, multicast, unique-local v6, ...) is refused. The connection goes to
the address that was checked, so a second DNS answer cannot swap it. Every redirect hop goes through the same checks,
and there are at most three.
"""

import http.client
import ipaddress
import socket
import ssl
import sys
import urllib.request
from urllib.parse import urlsplit

MAX_REDIRECTS = 3
CREDENTIAL_HEADERS = {"authorization", "cookie", "x-subscription-token"}

_BLOCKED = [ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24",
    "192.0.2.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4",
    "240.0.0.0/4", "::/128", "::1/128", "64:ff9b::/96", "100::/64", "2001:db8::/32", "fc00::/7", "fe80::/10",
    "ff00::/8",
)]


class Blocked(Exception):
    """A URL or an address the search may not reach."""


class UnsafeAddress(OSError):
    """Raised while connecting; urllib wraps it in URLError, `Blocked` is raised from that."""


def is_public(address):
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if any(ip in net for net in _BLOCKED if net.version == ip.version):
        return False
    return ip.is_global and not ip.is_multicast


def check_url(url):
    """https, a host name, no user or password, a valid port. Raises Blocked."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise Blocked("bad url") from None
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise Blocked("not https")
    if port is not None and not 0 < port < 65536:
        raise Blocked("bad port")
    return url


def resolve_public(host, port, getaddrinfo=socket.getaddrinfo):
    """The host's addresses; every one must be public (a mixed answer is refused as a whole)."""
    try:
        infos = getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise OSError(f"cannot resolve: {type(exc).__name__}") from None
    addrs = [(family, sockaddr) for family, _, _, _, sockaddr in infos if family in (socket.AF_INET, socket.AF_INET6)]
    if not addrs:
        raise OSError("no address")
    if not all(is_public(sockaddr[0]) for _, sockaddr in addrs):
        raise UnsafeAddress("not a public address")
    return addrs


class PublicHTTPSConnection(http.client.HTTPSConnection):
    resolver = staticmethod(resolve_public)

    def connect(self):
        if getattr(self, "_tunnel_host", None):
            raise UnsafeAddress("proxy")
        last = None
        sock = None
        for family, sockaddr in self.resolver(self.host, self.port):
            sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT else None)
                sock.connect(sockaddr)
                break
            except OSError as exc:
                last = exc
                sock.close()
                sock = None
        if sock is None:
            raise last or OSError("cannot connect")
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _context():
    """The system's own certificates, and on Windows certifi's too: Windows fetches a missing root only for its own
    programs, so on a new computer Python knows few of them."""
    context = ssl.create_default_context()
    if sys.platform == "win32":
        try:
            import certifi
            context.load_verify_locations(certifi.where())
        except (ImportError, OSError):
            pass
    return context


class PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self):
        super().__init__(context=_context())

    def https_open(self, req):
        return self.do_open(PublicHTTPSConnection, req, context=self._context)


class NoHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        raise Blocked("not https")


class CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS
    max_repeats = 1

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        # An API key or login sent to one host is never handed on to the host a redirect points at.
        if new is not None and urlsplit(newurl).hostname != urlsplit(req.full_url).hostname:
            for name in [h for h in new.headers if h.lower() in CREDENTIAL_HEADERS]:
                del new.headers[name]
        return new


def build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoHTTPHandler(), PublicHTTPSHandler(),
                                       CheckedRedirectHandler())
