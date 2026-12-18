"""Read-only central fleet dashboard: GET /fleet (and /) renders the scs.fleet_summary/1 operator table and
GET /api/fleet returns it as JSON, one live /healthz per store, on 127.0.0.1 by default."""

from __future__ import annotations

import html
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from scs.site import fleet_summary
from scs.site.fleet import FleetConfig, http_json

COLOURS = {"ok": "#1a7f37", "warn": "#9a6700", "critical": "#cf222e", "unreachable": "#cf222e"}


def page(s: dict[str, Any]) -> str:
    """The operator table as HTML; rows are tinted for warn, critical, privacy breach or unreachable."""
    rows = []
    for r in s["stores"]:
        bad = r["privacy_ok"] is False
        colour = COLOURS.get(r["state"], "#57606a")
        if bad or r["state"] in ("critical", "unreachable"):
            tint = ' style="background:#ffebe9"'
        else:
            tint = ' style="background:#fff8c5"' if r["state"] == "warn" else ""
        share = "-" if r["cap_share"] is None else f"{r['cap_share'] * 100:.0f}%"
        age = r["oldest_open_age_s"]
        oldest = "-" if age is None else f"{age / 86400:.1f}d" if age >= 86400 else f"{age / 3600:.1f}h"
        priv = {True: "ok", False: "BREACH", None: "unknown"}[r["privacy_ok"]]
        cells = [
            html.escape(str(r["store_id"])),
            f'<b style="color:{colour}">{r["state"]}</b>',
            "-" if r["open"] is None else str(int(r["open"])),
            share,
            oldest,
            '<b style="color:#cf222e">BREACH</b>' if bad else priv,
        ]
        rows.append(f"<tr{tint}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in ("store", "queue", "open", "fullest cap", "oldest", "privacy"))
    totals = (
        f"total open {s['total_open']} &middot; backlog flagged {s['stores_backlog_flagged']} &middot; "
        f"privacy breach {s['stores_privacy_breach']} &middot; not reporting {s['stores_not_reporting']}"
    )
    return (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">'
        "<title>Fleet</title><style>body{font:14px system-ui;margin:2em}table{border-collapse:collapse}"
        "td,th{padding:4px 12px;border-bottom:1px solid #d0d7de;text-align:left}</style>"
        f"<h1>Fleet</h1><p>as of {html.escape(str(s['at']))}</p><table><tr>{head}</tr>{''.join(rows)}</table>"
        f"<p>{totals}</p>"
    )


def make_handler(cfg: FleetConfig) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            path = self.path.split("?", 1)[0]
            if path not in ("/", "/fleet", "/api/fleet"):
                self.send_error(404)
                return
            s = fleet_summary.scrape(cfg.stores, http_json)
            if path == "/api/fleet":
                ctype, body = "application/json", json.dumps(s)
            else:
                ctype, body = "text/html; charset=utf-8", page(s)
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    return Handler


def serve(
    cfg: FleetConfig, stop: threading.Event, host: str = "127.0.0.1", port: int = 8090
) -> ThreadingHTTPServer:
    """Start the fleet view on a daemon thread; it shuts down when `stop` is set."""
    srv = ThreadingHTTPServer((host, port), make_handler(cfg))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def stopper() -> None:
        stop.wait()
        srv.shutdown()

    threading.Thread(target=stopper, daemon=True).start()
    return srv
