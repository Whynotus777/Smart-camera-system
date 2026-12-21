"""Shared HTTP cache validators: If-None-Match matching (RFC 9110 weak comparison, lists and *) and the
ETag basis for fleet JSON/HTML with the volatile snapshot age removed, so unchanged state keeps its ETag."""

from __future__ import annotations

import json
import re
from typing import Any


def etag_matches(header: str | None, etag: str) -> bool:
    """Whether an If-None-Match header matches etag: *, exact, comma-separated lists, weak W/ ignored."""
    if header is None:
        return False
    if header.strip() == "*":
        return True
    tags = [t.strip().removeprefix("W/") for t in header.split(",")]
    return etag in tags


def fleet_etag_basis(body: str, ctype: str) -> bytes:
    """Bytes an ETag hashes: a JSON object without its snapshot_age_s, otherwise the body as sent."""
    if ctype.startswith("application/json"):
        try:
            obj: Any = json.loads(body)
        except ValueError:
            return body.encode()
        if isinstance(obj, dict) and "snapshot_age_s" in obj:
            obj = {k: v for k, v in obj.items() if k != "snapshot_age_s"}
            return json.dumps(obj, sort_keys=True).encode()
    return body.encode()


SNAPSHOT_AGE = re.compile(r"snapshot age \d+ s")


def fleet_html_etag_basis(body: str) -> bytes:
    """Bytes a fleet HTML ETag hashes: the page with its \"snapshot age N s\" text neutralized."""
    return SNAPSHOT_AGE.sub("snapshot age N s", body).encode()


AGE_GAUGE = re.compile(r"^scs_fleet_snapshot_age_seconds ")


def fleet_probe_etag_basis(body: str, path: str) -> bytes:
    """Bytes a fleet /healthz or /metrics ETag hashes: the body without its growing snapshot age."""
    if path == "/metrics":
        return "\n".join(line for line in body.split("\n") if not AGE_GAUGE.match(line)).encode()
    try:
        obj: Any = json.loads(body)
    except ValueError:
        return body.encode()
    if isinstance(obj, dict):
        obj = {k: v for k, v in obj.items() if k != "age_s"}
        return json.dumps(obj, sort_keys=True).encode()
    return body.encode()
