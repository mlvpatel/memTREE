"""Zero-dependency network classification, shared by llm.py and embed.py so
neither embedding nor retrieval transitively imports the other's layer.

Extracted so `retrieve.py` (which imports `embed.Embedder`) never pulls in the
LLM gateway module — the "retrieval never imports llm" invariant (rules R1)
must hold on the actual import graph, not just retrieve.py's own source text.

Local means loopback: this machine and nothing else (decision 25). A LAN address
is another machine, so it needs MEMTREE_ALLOW_HOSTS like any other host; plain http
is then allowed only to a private IP literal, never to a name or a public address.
Link-local / IMDS (169.254.0.0/16, fe80::/10) and `*.local` names are never local.
"""

from __future__ import annotations

import ipaddress
import os
import sys
import urllib.parse
import urllib.request
from typing import Optional, Union

from .errors import MemTreeError

_IPAddr = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

# This machine. Everything else, the LAN included, is off it.
_LOOPBACK: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
)
# Off this machine but on a private network: once allowlisted, plain http may reach one
# of these (a LAN Ollama has no TLS). A hostname gets no such pass: without resolving
# it (offline, fail-closed) we cannot tell a LAN box from a public server.
_PRIVATE_NETS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),  # RFC1918
    ipaddress.ip_network("172.16.0.0/12"),  # RFC1918
    ipaddress.ip_network("192.168.0.0/16"),  # RFC1918
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale, and carrier CGNAT
    ipaddress.ip_network("fc00::/7"),  # IPv6 unique-local (ULA)
)


def _unmap(ip: _IPAddr) -> _IPAddr:
    """Unwrap an IPv4-mapped IPv6 literal (::ffff:a.b.c.d) to its v4 form so
    privacy/loopback checks see the real address on every Python 3.12.x patch
    (older patches classify these inconsistently)."""
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped if mapped is not None else ip


def _ip(host: str) -> Optional[_IPAddr]:
    try:
        return _unmap(ipaddress.ip_address(host))
    except ValueError:
        return None  # a hostname


def _within(host: str, nets: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]) -> bool:
    ip = _ip(host)
    return ip is not None and any(ip in net for net in nets if ip.version == net.version)


def endpoint_is_local(url: Optional[str]) -> bool:
    """True for this machine only: `localhost` and loopback addresses (decision 25).

    We do not resolve DNS here (offline, fail-closed), so any other hostname, `*.local`
    included, is not local. Neither is a LAN address, link-local or IMDS."""
    if not url:
        return True
    host = urllib.parse.urlparse(url).hostname or ""
    return host == "localhost" or _within(host, _LOOPBACK)


def allow_hosts() -> set[str]:
    """Hosts opted into via MEMTREE_ALLOW_HOSTS (comma and/or whitespace separated).

    Tokens may be bare hostnames or full URLs; URL tokens contribute their hostname.
    """
    raw = os.environ.get("MEMTREE_ALLOW_HOSTS", "")
    hosts: set[str] = set()
    for tok in raw.replace(",", " ").split():
        token = tok.strip()
        if not token:
            continue
        if "://" in token:
            token = urllib.parse.urlparse(token).hostname or token
        hosts.add(token)
    return hosts


def assert_endpoint_allowed(url: Optional[str], *, purpose: str) -> None:
    """Fail closed: non-local URL without allowlist → warn AND raise.

    Allowlisted external endpoints still warn (P4: memory-derived text leaves
    this machine) but are permitted.
    """
    if endpoint_is_local(url):
        return
    parsed = urllib.parse.urlparse(url or "")
    host = parsed.hostname or ""
    if host not in allow_hosts():
        print(
            f"memTREE: WARNING — {purpose} endpoint {url} is not local; "
            "memory-derived text would leave this machine.",
            file=sys.stderr,
        )
        raise MemTreeError(
            f"{purpose} endpoint {url!r} is not local — memory text would leave "
            f'this machine. Opt in explicitly: MEMTREE_ALLOW_HOSTS="{host}"'
        )
    if parsed.scheme != "https" and not _within(host, _PRIVATE_NETS):
        raise MemTreeError(
            f"{purpose} endpoint {url!r} would carry memory text in the clear: use https. "
            "Plain http is allowed only to a private IP address on your own network"
        )
    print(
        f"memTREE: WARNING — external {purpose} endpoint {url}; "
        "memory-derived text leaves this machine.",
        file=sys.stderr,
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so a local URL cannot bounce to IMDS / the public net."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise MemTreeError(
            f"HTTP redirect to {newurl} refused — re-validate the final URL "
            "(redirects are disabled on embed/LLM calls)"
        )


def urlopen_guarded(req: urllib.request.Request, timeout: int = 60):
    """urlopen that never follows redirects (final-URL re-validation by refusal) and
    never uses a proxy: urllib honours proxy variables by default, so a call the gate
    passed as local would go wherever the environment pointed it."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    return opener.open(req, timeout=timeout)
