"""Writes the three browser security headers every site HTTP response carries (nosniff, frame DENY,
no-referrer), so the fleet dashboard and the store status server share one definition."""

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
