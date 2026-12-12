"""
Upload security: file type/size validation and SSRF protection for URLs.

Design note — SSRF defense-in-depth:
  1. Scheme allow-list (http/https only).
  2. IP-literal check: private/loopback ranges rejected before DNS.
  3. DNS resolution: all resolved IPs checked against blocked networks.
  4. Post-redirect re-validation: the final URL is re-checked after httpx follows
     any redirects (see IngestionService.ingest_url).

This does not guarantee prevention of all SSRF vectors (e.g., DNS rebinding).
Document this as defense-in-depth, not a complete mitigation.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse

from src.core.errors import FileTooLargeError, SSRFError, UnsupportedFileTypeError

# ── File validation ───────────────────────────────────────────────────────────

_EXTENSION_MAP: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "docx",
    ".csv": "csv",
    ".txt": "txt",
    ".md": "txt",
}


def validate_upload(filename: str, size_bytes: int, max_mb: int) -> str:
    """
    Validate a file upload. Returns the normalised source type.
    Raises UnsupportedFileTypeError or FileTooLargeError on failure.
    """
    ext = Path(filename).suffix.lower()
    source_type = _EXTENSION_MAP.get(ext)
    if source_type is None:
        raise UnsupportedFileTypeError(ext or "(no extension)")

    if size_bytes > max_mb * 1024 * 1024:
        raise FileTooLargeError(max_mb)

    return source_type


# ── SSRF protection ───────────────────────────────────────────────────────────

_BLOCKED_NETWORKS: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = [
    ipaddress.ip_network("0.0.0.0/8"),        # "this" network
    ipaddress.ip_network("10.0.0.0/8"),        # RFC 1918 private
    ipaddress.ip_network("100.64.0.0/10"),     # shared address space
    ipaddress.ip_network("127.0.0.0/8"),       # loopback
    ipaddress.ip_network("169.254.0.0/16"),    # link-local / AWS metadata
    ipaddress.ip_network("172.16.0.0/12"),     # RFC 1918 private
    ipaddress.ip_network("192.0.0.0/24"),      # IETF protocol assignments
    ipaddress.ip_network("192.168.0.0/16"),    # RFC 1918 private
    ipaddress.ip_network("198.51.100.0/24"),   # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),    # TEST-NET-3
    ipaddress.ip_network("240.0.0.0/4"),       # reserved
    ipaddress.ip_network("::1/128"),           # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),          # IPv6 unique local
    ipaddress.ip_network("fe80::/10"),         # IPv6 link-local
]

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})


def _assert_ip_safe(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, url: str) -> None:
    """Raise SSRFError if the IP object falls in a blocked range."""
    for net in _BLOCKED_NETWORKS:
        if ip in net:
            raise SSRFError(url)


def validate_url_basic(url: str) -> str:
    """
    Synchronous SSRF pre-checks (scheme, hostname presence, IP literals).
    Returns the hostname for the caller.
    Suitable for unit tests without needing a real network or mocking.
    """
    parsed = urlparse(url)

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(url)

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError(url)

    # If the hostname is an IP literal, check it immediately — no DNS needed.
    # ipaddress.ip_address() raises ValueError for plain hostnames, so this
    # branch only runs for strings like "192.168.1.1" or "[::1]".
    try:
        ip_obj = ipaddress.ip_address(hostname)
        _assert_ip_safe(ip_obj, url)
        return hostname  # Safe IP literal confirmed.
    except ValueError:
        pass  # Not an IP literal — hostname, DNS check needed.

    return hostname


async def validate_url_ssrf(url: str) -> None:
    """
    Full SSRF validation: basic checks + async DNS resolution.
    Raises SSRFError for any private/loopback/metadata address.
    """
    hostname = validate_url_basic(url)

    # Already validated if it was an IP literal (validate_url_basic would
    # have raised if unsafe; a safe IP literal just returns).
    try:
        ipaddress.ip_address(hostname)
        return  # safe IP literal — DNS step not needed
    except ValueError:
        pass

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except OSError:
        raise SSRFError(url)

    if not infos:
        raise SSRFError(url)

    for info in infos:
        try:
            ip_obj = ipaddress.ip_address(info[4][0])
        except ValueError:
            raise SSRFError(url)
        _assert_ip_safe(ip_obj, url)
