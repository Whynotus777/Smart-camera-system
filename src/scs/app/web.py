"""Minimal review page + API (stand-in for T10's review queue service).

Standard library only (`http.server`), so the M1 flow and its CI test need no new
dependency. T10 replaces it with its FastAPI service; the endpoints below are the
contract `tests/integration/` drives, so T10 should keep them (or update the tests
in the same PR):

    GET  /                               HTML review queue (clips play inline)
    GET  /api/alerts                     [{alert, clip, review}]
    POST /api/alerts/<id>/review         {"decision": "confirmed"|"dismissed", "reason", "reviewer",
                                          "request_id"} → 200 {review, created} | 409 conflict
    GET  /clips/<alert_id>.mp4           clip, with HTTP Range support (browsers seek with it)
    GET  /healthz

A 200 on POST means the outcome is committed to SQLite (synchronous=FULL) and exported
as a label. Retrying the same decision is safe (idempotent); a different decision for
an already-reviewed alert is a 409.

Binds 127.0.0.1 by default: clips show people, and access control is M3 work.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import stat
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from scs.app import config as cfgmod
from scs.app.crash import crashpoint
from scs.app.labels import export_labels
from scs.app.roles import clip_dir, db_path, log, role_lock
from scs.app.store import DECISIONS, ReviewConflict, Store
from scs.site.http_cache import etag_matches
from scs.site.sec_headers import QuietServer, send_default_no_store, send_security_headers


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object hook that rejects a repeated key, so the stored review matches the only value sent."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


CONTROL = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]"
)  # C0 controls and DEL bar tab/LF/CR, plus bidi overrides and isolates
INVISIBLE = re.compile(
    r"[\u0080-\u009f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u2060-\u2065\u206a-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\ufff9-\ufffb\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e00ff\U000e0100-\U000e0fff\u2028\u2029\u2800\ufdd0-\ufdef\ufffe\uffff\U0001fffe\U0001ffff\U0002fffe\U0002ffff\U0003fffe\U0003ffff\U0004fffe\U0004ffff\U0005fffe\U0005ffff\U0006fffe\U0006ffff\U0007fffe\U0007ffff\U0008fffe\U0008ffff\U0009fffe\U0009ffff\U000afffe\U000affff\U000bfffe\U000bffff\U000cfffe\U000cffff\U000dfffe\U000dffff\U000efffe\U000effff\U000ffffe\U000fffff\U0010fffe\U0010ffff]"
)  # invisible format chars, C1 controls, tag chars, U+2028/2029, braille blank, noncharacters
MAX_REVIEW_BODY = 64 * 1024  # a review is a few short JSON fields
REVIEW_RE = re.compile(r"^/api/alerts/([0-9a-f]{32})/review$")
CLIP_RE = re.compile(r"^/clips/([0-9a-f]{32})\.mp4$")


class App:
    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.cfg = cfgmod.load(workdir)
        self.store = Store(db_path(workdir))
        self.lock = threading.Lock()  # one sqlite connection, serialized across request threads

    def export(self, only: str | None = None, missing_only: bool = False) -> list[Path]:
        return export_labels(
            self.store,
            self.workdir / "labels",
            self.cfg.label_dataset_id,
            self.cfg.camera_profile,
            only,
            missing_only,
        )

    def alerts_json(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.store.alerts()
        return [
            {
                "alert": json.loads(a.model_dump_json()),
                "clip": None
                if j is None
                else {
                    "status": j.status,
                    "clip_start": j.clip_start,
                    "clip_end": j.clip_end,
                    "event_ts": a.ts_open,
                },
                "review": None if r is None else r.__dict__,
            }
            for a, j, r in rows
        ]


def _page(items: list[dict[str, Any]]) -> str:
    cards = []
    for it in items:
        a, clip, rev = it["alert"], it["clip"], it["review"]
        aid = a["alert_id"]
        pre = post = ""
        if clip and clip["status"] == "done":
            pre = f"{clip['event_ts'] - clip['clip_start']:.1f}"
            post = f"{clip['clip_end'] - clip['event_ts']:.1f}"
            media = f'<video controls preload="metadata" width="480" src="/clips/{aid}.mp4"></video>'
        else:
            media = f"<p>clip {html.escape(clip['status'] if clip else 'missing')}…</p>"
        if rev:
            action = f"<p><b>{html.escape(rev['decision'])}</b> {html.escape(rev.get('reason') or '')}</p>"
        else:
            action = (
                f'<p><input id="r-{aid}" placeholder="reason code (optional)"> '
                f"<button onclick=\"review('{aid}','confirmed')\">Confirm</button> "
                f"<button onclick=\"review('{aid}','dismissed')\">Dismiss</button></p>"
            )
        title = f"{html.escape(', '.join(a['reason_codes']))} · {html.escape(a['camera_ids'][0])}"
        cards.append(
            f"<section><h3>{title}</h3><p><code>{aid}</code> · pre-roll {pre}s · post-roll {post}s"
            f" · status {html.escape(a['status'])}</p>"
            f"{media}{action}</section>"
        )
    body = "\n".join(cards) or "<p>No alerts yet. This page refreshes itself.</p>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>SCS review queue</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font:15px system-ui,sans-serif;margin:16px;max-width:760px}}section{{border:1px solid #ccc;
border-radius:8px;padding:8px 12px;margin:12px 0}}video{{max-width:100%}}</style></head><body>
<h1>Review queue</h1><p>Observable interactions worth reviewing. Nothing here asserts theft.</p>{body}
<script>
async function review(id, decision) {{
  const body = JSON.stringify({{decision, reason: document.getElementById('r-'+id).value || null,
                               reviewer: 'web', request_id: crypto.randomUUID()}});
  for (let i = 0; i < 20; i++) {{  // retry until the server confirms the outcome is stored
    try {{ const r = await fetch('/api/alerts/'+id+'/review', {{method:'POST', body,
             headers:{{'content-type':'application/json'}}}});
           if (r.ok || r.status === 409) return location.reload(); }} catch (e) {{}}
    await new Promise(res => setTimeout(res, 1000));
  }}
  alert('Could not record the review; try again.');
}}
if (!document.querySelector('input')) setTimeout(() => location.reload(), 5000);
</script></body></html>"""


class _PrefixedReader:
    """Puts one already-read line back in front of the request stream."""

    def __init__(self, first: bytes, rest: Any) -> None:
        self._first: bytes | None = first
        self._rest = rest

    def readline(self, limit: int = -1) -> bytes:
        if self._first is not None:
            first, self._first = self._first, None
            return first
        return self._rest.readline(limit)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rest, name)


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(QuietServer, BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
            pass

        def end_headers(self) -> None:
            """Every response carries nosniff, X-Frame-Options: DENY and Referrer-Policy: no-referrer."""
            send_security_headers(self)
            send_default_no_store(self)
            super().end_headers()

        def _send(
            self,
            code: int,
            body: bytes,
            ctype: str,
            extra: dict[str, str] | None = None,
            cache: str = "no-store",
        ) -> None:
            etag = None
            if cache == "no-cache" and code == 200:
                etag = '"' + hashlib.sha256(body).hexdigest()[:16] + '"'
                if etag_matches(self.headers.get("If-None-Match"), etag):
                    code, body = 304, b""
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            if etag:
                self.send_header("ETag", etag)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, obj: Any, cache: str = "no-store") -> None:
            self._send(code, json.dumps(obj).encode(), "application/json", cache=cache)

        def handle_one_request(self) -> None:
            """Skip empty lines before the request line, as RFC 9112 2.2 asks servers to."""
            while (line := self.rfile.readline(65537)) in (b"\r\n", b"\n"):
                pass
            if not line:
                self.close_connection = True
                return
            if not line.decode("latin-1").split():  # a line of only spaces or tabs is a bad request line
                self.close_connection = True
                self.raw_requestline = line  # not parsed yet by the stdlib
                self.command = ""  # not parsed yet; send_error checks it before writing the body
                self.requestline = line.decode("latin-1").rstrip()
                self.request_version = "HTTP/1.0"  # keep a status line on the error
                self.send_error(HTTPStatus.BAD_REQUEST, "Bad request syntax")
                return
            original = self.rfile
            self.rfile = _PrefixedReader(line, original)  # type: ignore[assignment]
            try:
                super().handle_one_request()
            finally:
                self.rfile = original

        def parse_request(self) -> bool:  # noqa: N802
            """Accept absolute-form targets (GET http://host/path), routing them like origin-form."""
            if not super().parse_request():
                return False
            if self.path[:7].lower() == "http://" or self.path[:8].lower() == "https://":
                try:
                    parts = urlsplit(self.path)
                except ValueError:  # malformed authority, e.g. an unclosed IPv6 bracket: route as-is, 404
                    return True
                self.path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            return True

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                return self._json(200, {"ok": True}, cache="no-cache")
            if self.path == "/api/alerts":
                return self._json(200, app.alerts_json(), cache="no-cache")
            if self.path in ("/", "/index.html"):
                page = _page(app.alerts_json()).encode()
                return self._send(200, page, "text/html; charset=utf-8", cache="no-cache")
            if m := CLIP_RE.match(self.path):
                return self._clip(m.group(1))
            self._json(404, {"error": "not found"})

        def _clip(self, alert_id: str) -> None:
            p = clip_dir(app.workdir) / f"{alert_id}.mp4"
            if p.is_symlink() or not p.is_file():  # missing, a symlink, or not a regular file
                return self._json(404, {"error": "clip not ready"})
            try:
                # O_NOFOLLOW: a symlink swapped in after the check fails instead of being followed.
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as f:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:  # hard links can expose outside files
                        return self._json(404, {"error": "clip not ready"})
                    data = f.read()
            except OSError:  # unreadable, a symlink, or removed between the check and the open
                return self._json(404, {"error": "clip not ready"})
            rng = (self.headers.get("Range") or "").strip(" \t") or None  # trailing OWS is not part of it
            if self.headers.get("If-Range") is not None:
                rng = None  # no ETag or Last-Modified is sent, so no If-Range validator can match: send all
            if rng and rng[:6].lower() == "bytes=":  # range units are case-insensitive
                rng = "bytes=" + rng[6:]
            if rng and (m := re.match(r"bytes=(?:(\d+)-(\d*)|-(\d+))$", rng)):
                # Positions past any clip saturate at len(data); avoids int() failing past 4300 digits.
                nums = []
                for g in m.groups():
                    g = (g or "").lstrip("0")  # leading zeros count toward int()'s 4300-digit limit
                    nums.append(len(data) if len(g) > 20 else int(g or 0))
                if m.group(3) is not None:  # suffix range: the last N bytes
                    start, end = max(len(data) - nums[2], 0), len(data) - 1
                else:
                    start = nums[0]
                    end = nums[1] if m.group(2) else len(data) - 1
                if start >= len(data) or start > end:
                    return self._send(416, b"", "video/mp4", {"Content-Range": f"bytes */{len(data)}"})
                end = min(end, len(data) - 1)
                return self._send(
                    206,
                    data[start : end + 1],
                    "video/mp4",
                    {"Content-Range": f"bytes {start}-{end}/{len(data)}", "Accept-Ranges": "bytes"},
                )
            self._send(200, data, "video/mp4", {"Accept-Ranges": "bytes"})

        def do_OPTIONS(self) -> None:  # noqa: N802
            """OPTIONS answers 204 with the methods the review server implements."""
            self.send_response(204)
            self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            """A 501 for an unimplemented method (PUT, DELETE, PATCH) also names the implemented ones."""
            raw = getattr(self, "raw_requestline", b"")
            if self.request_version == "HTTP/0.9" and len(raw.split()) != 2:
                # Parse failed before the version was read; still send a status line, unlike real HTTP/0.9.
                self.request_version = "HTTP/1.0"
            if code == 501:
                self.send_response(501)
                self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
                api = self.path.split("?", 1)[0].startswith("/api/")
                data = b'{"error": "unsupported method"}' if api else b""
                self.send_header("Content-Type", "application/json" if api else "text/html;charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data and self.command != "HEAD":
                    self.wfile.write(data)
                return
            target = getattr(self, "path", None)
            if target is None:  # request line rejected before the path was stored
                words = getattr(self, "raw_requestline", b"").decode("latin-1").split()
                target = words[1] if len(words) >= 2 else ""
                if "://" in target[:8]:
                    target = "/" + target.split("://", 1)[1].partition("/")[2]
            if target.split("?", 1)[0].startswith("/api/"):  # /api/ errors are JSON, parser errors included
                data = json.dumps({"error": message or HTTPStatus(code).phrase}).encode()
                self.send_response(code, message)
                self.send_header("Connection", "close")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                return
            super().send_error(code, message, explain)

        def do_POST(self) -> None:  # noqa: N802
            m = REVIEW_RE.match(self.path)
            if not m:
                return self._json(404, {"error": "not found"})
            if self.headers.get_all("Transfer-Encoding"):
                return self._json(400, {"error": "Transfer-Encoding not supported"})
            if len({v.strip(" \t") for v in self.headers.get_all("Content-Length", ["0"])}) > 1:
                return self._json(400, {"error": "conflicting Content-Length"})
            raw = self.headers.get("Content-Length", "0").strip(" \t")
            if not (raw.isascii() and raw.isdigit()):
                return self._json(400, {"error": "invalid Content-Length"})
            if len(raw.lstrip("0")) > 20:  # certainly over the body cap; int() fails past 4300 digits
                return self._json(413, {"error": f"review body over {MAX_REVIEW_BODY} bytes"})
            n = int(raw.lstrip("0") or "0")
            if n > MAX_REVIEW_BODY:
                return self._json(413, {"error": f"review body over {MAX_REVIEW_BODY} bytes"})
            raw_body = self.rfile.read(n)
            if len(raw_body) < n:
                return self._json(400, {"error": "incomplete body"})
            try:
                body = json.loads(raw_body or b"{}", object_pairs_hook=unique_keys)
                if not isinstance(body, dict):
                    raise ValueError(body)
                decision = body["decision"]
                if decision not in DECISIONS:
                    raise ValueError(decision)
                if any(
                    body.get(k) is not None and not isinstance(body[k], str)
                    for k in ("reason", "reviewer", "request_id")
                ):
                    raise ValueError(body)
                for k in ("reason", "reviewer", "request_id"):
                    if isinstance(body.get(k), str):
                        body[k].encode()  # a lone surrogate cannot be stored or sent back as UTF-8
                if any(
                    isinstance(body.get(k), str) and CONTROL.search(body[k])
                    for k in ("reason", "reviewer", "request_id")
                ):
                    raise ValueError(body)
                if any(
                    isinstance(body.get(k), str) and INVISIBLE.search(body[k])
                    for k in ("reviewer", "request_id")
                ):
                    raise ValueError(body)
            except (ValueError, KeyError, json.JSONDecodeError, UnicodeEncodeError, RecursionError):
                return self._json(400, {"error": f"body must be JSON with decision in {DECISIONS}"})
            try:
                with app.lock:
                    rev, created = app.store.record_review(
                        m.group(1),
                        decision,
                        str(body.get("request_id") or uuid.uuid4()),
                        reason=body.get("reason"),
                        reviewer=body.get("reviewer"),
                    )
                    crashpoint("web.after_commit")  # stored, not yet exported or acked
                    app.export(only=m.group(1))
                    crashpoint("web.before_response")
            except KeyError:
                return self._json(404, {"error": "unknown alert"})
            except ReviewConflict as e:
                return self._json(HTTPStatus.CONFLICT, {"error": str(e)})
            self._json(200, {"review": rev.__dict__, "created": created})

    return Handler


def run_web(workdir: Path) -> None:
    with role_lock(workdir, "web"):
        app = App(workdir)
        with app.lock:
            # Repair a crash between a committed review and its export. Only missing labels:
            # rewriting all of them made startup O(reviews) fsyncs (slow restarts under load).
            app.export(missing_only=True)
        srv = ThreadingHTTPServer((app.cfg.host, app.cfg.port), make_handler(app))
        srv.daemon_threads = True
        log("web", f"review queue on http://{app.cfg.host}:{app.cfg.port}/")
        srv.serve_forever()
