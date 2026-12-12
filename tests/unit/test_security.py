"""Unit tests for upload validation and SSRF guard (synchronous / static checks)."""

from __future__ import annotations

import pytest

from src.core.errors import FileTooLargeError, SSRFError, UnsupportedFileTypeError
from src.security.upload import validate_upload, validate_url_basic


# ── File validation ───────────────────────────────────────────────────────────

def test_valid_pdf_accepted() -> None:
    assert validate_upload("report.pdf", 100, 25) == "pdf"


def test_valid_docx_accepted() -> None:
    assert validate_upload("notes.docx", 100, 25) == "docx"


def test_valid_doc_accepted() -> None:
    assert validate_upload("old.doc", 100, 25) == "docx"


def test_valid_csv_accepted() -> None:
    assert validate_upload("data.csv", 100, 25) == "csv"


def test_valid_txt_accepted() -> None:
    assert validate_upload("readme.txt", 100, 25) == "txt"


def test_valid_md_accepted() -> None:
    assert validate_upload("notes.md", 100, 25) == "txt"


def test_unsupported_extension_raises() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_upload("evil.exe", 100, 25)


def test_no_extension_raises() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_upload("noext", 100, 25)


def test_file_too_large_raises() -> None:
    with pytest.raises(FileTooLargeError):
        validate_upload("big.pdf", 26 * 1024 * 1024, 25)


def test_file_at_limit_accepted() -> None:
    limit = 25 * 1024 * 1024
    assert validate_upload("edge.pdf", limit, 25) == "pdf"


# ── SSRF validation — static / IP-literal checks (no DNS) ────────────────────

def test_loopback_ip_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("http://127.0.0.1/secret")


def test_private_10_range_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("http://10.0.0.1/data")


def test_private_192168_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("http://192.168.1.100/admin")


def test_link_local_aws_metadata_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("http://169.254.169.254/latest/meta-data/")


def test_ipv6_loopback_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("http://[::1]/secret")


def test_non_http_scheme_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("ftp://example.com/file")


def test_file_scheme_blocked() -> None:
    with pytest.raises(SSRFError):
        validate_url_basic("file:///etc/passwd")


def test_public_ip_allowed() -> None:
    # 8.8.8.8 is Google DNS — a public address, should pass static check
    hostname = validate_url_basic("http://8.8.8.8/")
    assert hostname == "8.8.8.8"


def test_https_public_hostname_allowed() -> None:
    # Hostname check only (no DNS here) — should not raise
    hostname = validate_url_basic("https://example.com/page")
    assert hostname == "example.com"
