"""Zero-dependency network classification, shared by llm.py and embed.py so
neither embedding nor retrieval transitively imports the other's layer.

Extracted so `retrieve.py` (which imports `embed.Embedder`) never pulls in the
LLM gateway module — the "retrieval never imports llm" invariant (rules R1)
must hold on the actual import graph, not just retrieve.py's own source text.
"""

from __future__ import annotations

import ipaddress
import urllib.parse
from typing import Optional, Union

_IPAddr = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def _unmap(ip: _IPAddr) -> _IPAddr:
    """Unwrap an IPv4-mapped IPv6 literal (::ffff:a.b.c.d) to its v4 form so
    privacy/loopback checks see the real address on every Python 3.12.x patch
    (older patches classify these inconsistently)."""
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped if mapped is not None else ip


def endpoint_is_local(url: Optional[str]) -> bool:
    """True for loopback / RFC1918 / link-local / Tailscale CGNAT / .local."""
    if not url:
        return True
    host = urllib.parse.urlparse(url).hostname or ""
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return True
    try:
        ip: _IPAddr = _unmap(ipaddress.ip_address(host))
    except ValueError:
        return False
    if ip in ipaddress.ip_network("100.64.0.0/10"):  # Tailscale CGNAT
        return True
    return ip.is_private or ip.is_loopback or ip.is_link_local
