"""Zero-dependency network classification, shared by llm.py and embed.py so
neither embedding nor retrieval transitively imports the other's layer.

Extracted so `retrieve.py` (which imports `embed.Embedder`) never pulls in the
LLM gateway module — the "retrieval never imports llm" invariant (rules R1)
must hold on the actual import graph, not just retrieve.py's own source text.

Local means loopback + RFC1918 + Tailscale CGNAT (100.64.0.0/10) + IPv6 ULA.
Link-local / IMDS (169.254.0.0/16, fe80::/10) and `*.local` hostnames are NOT
local — allowlist them explicitly via MEMTREE_ALLOW_HOSTS if you really mean it.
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

# Trusted "on this machine / this LAN" ranges. Not: link-local, not: unspecified.
_LOCAL_NETS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),  # IPv4 loopback
    ipaddress.ip_network("10.0.0.0/8"),  # RFC1918
    ipaddress.ip_network("172.16.0.0/12"),  # RFC1918
    ipaddress.ip_network("192.168.0.0/16"),  # RFC1918
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale / CGNAT (already intended)
    ipaddress.ip_network("::1/128"),  # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),  # IPv6 unique-local (ULA)
)


def _unmap(ip: _IPAddr) -> _IPAddr:
    """Unwrap an IPv4-mapped IPv6 literal (::ffff:a.b.c.d) to its v4 form so
    privacy/loopback checks see the real address on every Python 3.12.x patch
    (older patches classify these inconsistently)."""
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped if mapped is not None else ip


def endpoint_is_local(url: Optional[str]) -> bool:
    """True for loopback, RFC1918, Tailscale CGNAT, and IPv6 ULA.

    Hostnames (including `*.local`) are not trusted without an IP that falls in
    those ranges — we do not resolve DNS here (offline, fail-closed). Link-local
    and IMDS (`169.254.169.254`) are never local.
    """
    if not url:
        return True
    host = urllib.parse.urlparse(url).hostname or ""
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip: _IPAddr = _unmap(ipaddress.ip_address(host))
    except ValueError:
        return False  # any hostname, including *.local
    return any(ip in net for net in _LOCAL_NETS if ip.version == net.version)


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
    host = urllib.parse.urlparse(url or "").hostname or ""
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
    """urlopen that never follows redirects (final-URL re-validation by refusal)."""
    opener = urllib.request.build_opener(_NoRedirect)
    return opener.open(req, timeout=timeout)
