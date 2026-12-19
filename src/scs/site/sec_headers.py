"""Writes the three browser security headers every site HTTP response carries (nosniff, frame DENY,
no-referrer), plus no-store Cache-Control when a response set none, shared by fleet, status and review."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler

SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
)


def send_security_headers(handler: BaseHTTPRequestHandler) -> None:
    for name, value in SECURITY_HEADERS:
        handler.send_header(name, value)


def send_default_no_store(handler: BaseHTTPRequestHandler) -> None:
    """Adds Cache-Control: no-store unless the response already chose a Cache-Control (send_error paths)."""
    sent = getattr(handler, "_headers_buffer", [])
    if not any(line.lower().startswith(b"cache-control:") for line in sent):
        handler.send_header("Cache-Control", "no-store")
