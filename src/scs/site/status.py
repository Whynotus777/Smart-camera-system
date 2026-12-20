"""Local status endpoint and one-page dashboard (stream health, disk, events per hour) built only from
what the other roles already write, so watching a store never adds load to recording or inference.

Segment ages come from disk, inference health from the live role's atomic snapshot and counts from
the event log, so this role can crash or restart without touching anything else. `GET /healthz`
answers 503 when any camera is stale, the live snapshot is old or a clock is off by more than 1 s
(clock.py), so Docker, systemd or a fleet monitor can alert on one URL per store. Camera settings drift
(camconfig.py) is shown per camera in /api/status and on the page but never fails health: footage is fine.
`alerts` lists everything that needs a person (camera down, clock off, upload failing or stalled, disk past
the eviction threshold) in one place; upload and disk problems lose no footage, so they don't fail health.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import threading
import time
from collections.abc import Callable
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from zoneinfo import ZoneInfo

from scs.site import camconfig, metrics, watchdog
from scs.site import clock as clocks
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.http_cache import etag_matches
from scs.site.hwdetect import read_state as read_detector
from scs.site.hwvideo import read_state
from scs.site.quarantine import stats as quarantine_stats
from scs.site.recorder import newest_age
from scs.site.retention import LEDGER
from scs.site.sec_headers import QuietServer, send_default_no_store, send_security_headers
from scs.site.standby import read_state as read_standby

STALE_S = 30.0  # a camera whose newest segment or decoded frame is older than this is down
LIVE_STALE_S = 30.0  # the live role rewrites its snapshot every 5 s


def collect(
    cfg: StoreConfig,
    now: float | None = None,
    clock: dict[str, Any] | None = None,
    camconf: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = now or time.time()
    clk, conf = clock or {}, camconf or {}  # the pollers' newest results; empty until their first run
    root = cfg.store_dir
    try:
        live = json.loads((root / "state" / "live.json").read_text())
    except (OSError, ValueError):
        live = {}
    live_age = now - live["ts"] if "ts" in live else None
    log = EventLog(root / "db" / "events.sqlite")
    q = quarantine_stats(root)
    try:
        per_cam, per_hour, clips = log.per_camera(now - 3600), log.per_hour(now - 86400), log.clip_counts()
        shelf = log.shelf_counts()
    finally:
        log.close()
    local = datetime.fromtimestamp(now, ZoneInfo(cfg.timezone))
    cams = []
    for c in cfg.cameras:
        age = newest_age(root, c.camera_id, now) if c.record else None
        ing = live.get("cameras", {}).get(c.camera_id, {}).get("ingest", {})
        live_ok = not c.analytics or (
            live_age is not None
            and live_age < LIVE_STALE_S
            and ing.get("fresh_frame_age_s", STALE_S) < STALE_S
        )
        rec_ok = not c.record or (age is not None and age < STALE_S)
        cams.append(
            {
                "camera_id": c.camera_id,
                "role": c.role,
                "ok": rec_ok and live_ok,
                "recording_age_s": None if age is None else round(age, 1),
                "decode_fps": ing.get("fps"),
                "reconnects": ing.get("reconnects"),
                "errors": ing.get("errors"),
                "dropped": ing.get("dropped"),
                "events_1h": per_cam.get(c.camera_id, {}),
                "clock_drift_s": clk.get("camera_drift_s", {}).get(c.camera_id),
                "config": conf.get(c.camera_id),
            }
        )  # {"drift": {field: [now, wanted]}, "error"} or None
    disk = shutil.disk_usage(root if root.exists() else root.anchor)
    used_pct = round(100 * disk.used / disk.total, 1)
    clock_issues = clocks.issues(clock)
    up = upload_state(cfg, now)
    alerts = [
        {"key": f"camera:{c['camera_id']}", "text": f"{c['camera_id']} down"} for c in cams if not c["ok"]
    ]
    alerts += [{"key": "clock", "text": i} for i in clock_issues]
    if up["problem"]:
        alerts.append({"key": "upload", "text": up["problem"]})
    video = read_state(cfg.store_dir)
    if video and video["degraded"]:
        why = video["last_error"] or f"the {video['preference']} path did not open"
        alerts.append({"key": "video", "text": f"clip export is on the CPU path: {why}"})
    detector = read_detector(cfg.store_dir)
    if detector and detector["degraded"]:
        why = detector["last_error"] or f"the {detector['preference']} backend did not open"
        alerts.append({"key": "detector", "text": f"face detection is on the CPU: {why}"})
    standby = read_standby(cfg.store_dir)
    if standby and standby["state"] == "active":
        since = time.strftime("%H:%M:%S", time.localtime(standby["since"]))
        alerts.append(
            {
                "key": "standby",
                "text": f"primary {standby['peer']} is down: this standby box is "
                f"recording (epoch {standby['epoch']}, since {since})",
            }
        )
    if lost := evicted_alert(cfg, now):
        alerts.append({"key": "evicted", "text": lost})
    if used_pct > cfg.retention.disk_high_pct:
        alerts.append(
            {
                "key": "disk",
                "text": f"disk {used_pct}% used, above "
                f"{cfg.retention.disk_high_pct:g}%: oldest footage is being evicted",
            }
        )
    return {
        "store_id": cfg.site_id,
        "ts": now,
        "healthy": all(c["ok"] for c in cams) and not clock_issues,
        "alerts": alerts,
        **watchdog.healthz(cfg, now),
        "upload": up,
        "video": video,
        "detector": detector,
        "standby": standby,
        "live_snapshot_age_s": None if live_age is None else round(live_age, 1),
        "disk": {
            "used_pct": used_pct,
            "free_gb": round(disk.free / 1e9, 1),
            "evict_above_pct": cfg.retention.disk_high_pct,
        },
        "clock": {
            "ntp_offset_s": clk.get("ntp_offset_s"),
            "ntp_synced": clk.get("ntp_synced"),
            "checked_ts": clk.get("ts"),
            "issues": clock_issues,
        },
        "cameras": cams,
        "clips": clips,
        "events_per_hour": per_hour,
        "quarantine": q,
        "shelf_events": shelf,
        "shelf_unresolved": live.get("shelf_unresolved", []),
        "open": cfg.hours.is_open(local.hour, local.minute),
    }


def upload_state(cfg: StoreConfig, now: float) -> dict[str, Any]:
    """The upload role's last pass (state/upload.json) and what is wrong with it, if anything."""
    if cfg.upload.backend == "off":
        return {"backend": "off", "problem": None}
    try:
        st = json.loads((cfg.store_dir / "state" / "upload.json").read_text())
    except (OSError, ValueError):
        st = {}
    age = now - st["ts"] if "ts" in st else None
    problem = None
    if age is None or age > max(3 * cfg.upload.poll_s, 60):
        problem = "upload role not running" if age is None else f"upload role silent for {age:.0f} s"
    elif st.get("failed"):
        since = f" since {now - st['last_ok_ts']:.0f} s" if st.get("last_ok_ts") else ""
        problem = f"upload failing{since}: {st['failed']} files waiting ({st.get('error', '')})"
    return {
        "backend": cfg.upload.backend,
        "age_s": None if age is None else round(age, 1),
        **st,
        "problem": problem,
    }


def evicted_alert(cfg: StoreConfig, now: float, window_s: float = 86400) -> str | None:
    """Text for the evidence deleted under disk pressure in the last day (state/evicted.jsonl), if any."""
    try:
        lines = (cfg.store_dir / LEDGER).read_text().splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError):
        return None
    recent = [r for r in rows if now - r["ts"] < window_s]
    if not recent:
        return None
    clips = sum(r["kind"] == "clip_not_uploaded" for r in recent)
    return (
        f"disk pressure deleted {clips} clips before upload and {len(recent) - clips} footage segments "
        f"that clips still needed; last {now - recent[-1]['ts']:.0f} s ago ({LEDGER})"
    )


def _counts(d: dict[str, int]) -> str:
    return html.escape(", ".join(f"{k} {v}" for k, v in sorted(d.items())))


def _config_cell(conf: dict[str, Any] | None) -> str:
    if conf is None:
        return "?"
    if conf["error"]:
        return html.escape(conf["error"])
    return html.escape(", ".join(f"{k} {a}->{b}" for k, (a, b) in conf["drift"].items()) or "ok")


def _queue_line(s: dict[str, Any]) -> str:
    """The dashboard line for the labelling queue and privacy, from the same fields /healthz reports."""
    q, priv = s.get("queue"), s.get("privacy_ok")
    privacy = (
        "privacy: ok"
        if priv
        else "PRIVACY: blur before upload not enforced"
        if priv is False
        else "privacy: unknown"
    )
    if not q:
        return f"<p>Labelling queue: unavailable. {privacy}</p>"
    age = q.get("oldest_open_age_s")
    oldest = "none" if age is None else f"{age / 86400:.1f} days" if age >= 86400 else f"{age / 3600:.1f} h"
    bad = q.get("cap") in ("warn", "critical") or q.get("backlog") == "warn" or priv is False
    return (
        f"<p class={'bad' if bad else 'ok'}>Labelling queue: {q.get('open', 0)} open, fullest camera "
        f"{q.get('cap_share', 0):.0%} of the cap ({html.escape(str(q.get('cap', 'ok')))}), "
        f"backlog {html.escape(str(q.get('backlog', 'ok')))}, oldest open {oldest}. {privacy}</p>"
    )


def render(s: dict[str, Any]) -> str:
    esc = html.escape
    rows = "".join(
        f"<tr class={'ok' if c['ok'] else 'bad'}><td>{esc(c['camera_id'])}</td><td>{esc(c['role'])}</td>"
        f"<td>{'up' if c['ok'] else 'DOWN'}</td><td>{c['recording_age_s']}</td><td>{c['decode_fps']}</td>"
        f"<td>{c['reconnects']}</td><td>{c['clock_drift_s']}</td><td>{_config_cell(c['config'])}</td><td>{_counts(c['events_1h'])}</td></tr>"
        for c in s["cameras"]
    )
    hours: dict[int, dict[str, int]] = {}
    for r in s["events_per_hour"]:
        hours.setdefault(r["hour"], {})[r["type"]] = r["count"]
    hrows = "".join(
        f"<tr><td>{time.strftime('%m-%d %H:00', time.localtime(h))}</td><td>{_counts(t)}</td></tr>"
        for h, t in sorted(hours.items(), reverse=True)
    )
    d = s["disk"]
    return (
        "<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=10>"
        f"<title>{esc(s['store_id'])}</title><style>body{{font:14px system-ui;margin:2em}}"
        "td,th{padding:4px 10px;text-align:left}.bad{background:#fdd}.ok{background:#efe}</style>"
        f"<h1>{esc(s['store_id'])}: {'healthy' if s['healthy'] else 'ATTENTION'}</h1>"
        f"<p>Disk {d['used_pct']}% used, {d['free_gb']} GB free (oldest footage evicted above "
        f"{d['evict_above_pct']}%). Live snapshot age: {s['live_snapshot_age_s']} s. "
        f"Clips: {_counts(s['clips'])}. NTP offset: {s['clock']['ntp_offset_s']} s "
        f"(synced: {s['clock']['ntp_synced']}). {esc('; '.join(s['clock']['issues']))}</p>"
        + _queue_line(s)
        + f"<p class={'bad' if s['alerts'] else 'ok'}>Alerts: "
        f"{esc('; '.join(a['text'] for a in s['alerts']) or 'none')}</p>"
        "<table><tr><th>camera</th><th>role</th><th>state</th><th>rec age s</th><th>decode fps</th>"
        "<th>reconnects</th><th>clock drift s</th><th>camera config</th><th>events (1 h)</th>"
        f"</tr>{rows}</table>"
        f"<h2>Events per hour (24 h)</h2><table>{hrows}</table>"
    )


VOLATILE_KEYS = frozenset(
    {"ts", "checked_ts", "last_ok_ts", "age_s", "live_snapshot_age_s", "recording_age_s", "oldest_open_age_s"}
)
ELAPSED = re.compile(r"\b\d+ s\b")


def semantic(v: Any) -> Any:
    """Status value without request-time fields (ts, ages) or elapsed-second counts in alert text."""
    if isinstance(v, dict):
        return {k: semantic(x) for k, x in v.items() if k not in VOLATILE_KEYS}
    if isinstance(v, list):
        return [semantic(x) for x in v]
    if isinstance(v, str):
        return ELAPSED.sub("N s", v)
    return v


def make_handler(
    cfg: StoreConfig, clock: clocks.Poller | None = None, camconf: clocks.Poller | None = None
) -> type[BaseHTTPRequestHandler]:
    class Handler(QuietServer, BaseHTTPRequestHandler):
        head_only = False

        def do_HEAD(self) -> None:  # noqa: N802 (http.server API)
            self.head_only = True
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            self.head_only = self.command == "HEAD" and self.head_only
            path = self.path.split("?", 1)[0]
            if path not in ("/", "/api/status", "/healthz", "/metrics"):
                self.send_error(404)
                return
            s = collect(
                cfg, clock=clock.latest if clock else None, camconf=camconf.latest if camconf else None
            )
            code, ctype, body = 200, "application/json", json.dumps(s)
            if path == "/healthz":
                code = 200 if s["healthy"] else 503
                down = [c["camera_id"] for c in s["cameras"] if not c["ok"]]
                body = json.dumps(
                    {"healthy": s["healthy"], "down": down, "clock": s["clock"]["issues"]}
                    | watchdog.healthz(cfg)
                )
            elif path == "/metrics":
                ctype, body = metrics.CONTENT_TYPE, metrics.render(s)
            elif path == "/":
                ctype, body = "text/html; charset=utf-8", render(s)
            data = body.encode()
            basis = json.dumps([path, code, semantic(s)], sort_keys=True, default=str).encode()
            etag = '"' + hashlib.sha256(basis).hexdigest()[:16] + '"'
            if etag_matches(self.headers.get("If-None-Match"), etag):
                code, data = 304, b""
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("ETag", etag)
            self.end_headers()
            if not self.head_only:
                self.wfile.write(data)

        def do_OPTIONS(self) -> None:  # noqa: N802 (http.server API)
            """OPTIONS answers 204 with the methods the status server implements."""
            self.send_response(204)
            self.send_header("Allow", "GET, HEAD, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _not_allowed(self) -> None:
            self.send_response(405)
            self.send_header("Allow", "GET, HEAD, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_PUT = do_DELETE = do_PATCH = _not_allowed

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            """Unknown /api/ routes answer a JSON error, not the HTML error page."""
            if not self.path.split("?", 1)[0].startswith("/api/"):
                super().send_error(code, message, explain)
                return
            data = json.dumps({"error": HTTPStatus(code).phrase}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def end_headers(self) -> None:
            """Every response carries nosniff, X-Frame-Options: DENY and Referrer-Policy: no-referrer."""
            send_security_headers(self)
            send_default_no_store(self)
            super().end_headers()

        def log_message(self, *_: Any) -> None:
            pass

    return Handler


def serve(
    cfg: StoreConfig,
    stop: threading.Event,
    port: int | None = None,
    clock: clocks.Poller | None = None,
    camconf: clocks.Poller | None = None,
) -> ThreadingHTTPServer:
    """Start the status server on a daemon thread; it shuts down when `stop` is set."""
    addr = (cfg.dashboard.host, cfg.dashboard.port if port is None else port)
    srv = ThreadingHTTPServer(addr, make_handler(cfg, clock, camconf))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def stopper() -> None:
        stop.wait()
        srv.shutdown()

    threading.Thread(target=stopper, daemon=True).start()
    return srv


def run(cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print) -> None:
    """The `status` role."""
    srv = serve(
        cfg,
        stop,
        clock=clocks.Poller(lambda: clocks.measure(cfg), 60).start(stop),
        camconf=clocks.Poller(lambda: camconfig.drift_report(cfg), 300).start(stop),
    )
    say(f"[status] http://{cfg.dashboard.host}:{srv.server_port}/")
    stop.wait()
