"""Read-only central fleet dashboard: GET /fleet (and /) renders the scs.fleet_summary/1 operator table and
GET /api/fleet returns it as JSON and GET /healthz reports snapshot freshness, on 127.0.0.1 by default."""

from __future__ import annotations

import calendar
import csv
import hashlib
import html
import io
import json
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, parse_qsl, quote, unquote, urlencode, urlsplit

from scs.site import fleet_summary
from scs.site.fleet import FleetConfig, http_json
from scs.site.http_cache import etag_matches, fleet_etag_basis, fleet_html_etag_basis, fleet_probe_etag_basis
from scs.site.sec_headers import send_default_no_store, send_security_headers

COLOURS = {"ok": "#1a7f37", "warn": "#9a6700", "critical": "#cf222e", "unreachable": "#cf222e"}


def backlog_line(s: dict[str, Any], limit: int | None) -> str:
    """Fleet open total against fleet_backlog_warn; the monitor's snapshot state wins over a live estimate."""
    if limit is None:
        return "<p>fleet backlog alert: off</p>"
    state = s.get("fleet_backlog")
    if state is None:
        state = "firing" if s["total_open"] >= limit else "ok"
    text = f"fleet backlog: {s['total_open']} open across all stores, alert at {limit} ({state})"
    if state == "held":
        text += ": kept open because a store is unreachable"
    colour = {"firing": "#ffebe9", "held": "#fff8c5"}.get(state)
    return f'<p style="background:{colour};padding:4px 8px">{text}</p>' if colour else f"<p>{text}</p>"


def snapshot(path: Path, stale_after_s: float, now: float | None = None) -> dict[str, Any] | None:
    """The monitor's last saved summary with its age and a stale flag, or None if missing or unreadable."""
    try:
        s = json.loads(path.read_text())
        age = (time.time() if now is None else now) - calendar.timegm(
            time.strptime(s["at"], "%Y-%m-%dT%H:%M:%SZ")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return s | {"snapshot_age_s": round(max(age, 0.0), 1), "stale": age > stale_after_s}


def page(s: dict[str, Any], limit: int | None = 100) -> str:
    """The operator table as HTML; rows are tinted for warn, critical, privacy breach or unreachable."""
    ma = s.get("min_alerts_filter")
    lim = s.get("limit")
    suffix = html.escape(
        with_offset(
            with_limit(fleet_query(s.get("state_filter"), s.get("q_filter"), s.get("sort"), ma), lim),
            s.get("offset"),
        ),
        quote=False,
    )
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
            f'<a href="/fleet/stores/{quote(str(r["store_id"]), safe="")}">'
            f"{html.escape(str(r['store_id']))}</a>",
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
        f"<h1>Fleet</h1><p>as of {html.escape(str(s['at']))}</p>"
        '<p><a href="/fleet/alerts">alerts triage</a> &middot; '
        f'<a href="/fleet/stores.csv{suffix}">stores CSV</a> &middot; '
        f'<a href="/api/fleet{suffix}">JSON</a></p>'
        + '<form method="get" action="/fleet"><input type="search" name="q" placeholder="find store"'
        f' value="{html.escape(s.get("q_filter", ""), quote=True)}">'
        + (
            ""
            if "state_filter" not in s
            else f'<input type="hidden" name="state" value="{html.escape(s["state_filter"], quote=True)}">'
        )
        + (
            ""
            if "sort" not in s
            else f'<input type="hidden" name="sort" value="{html.escape(s["sort"], quote=True)}">'
        )
        + ("" if ma is None else f'<input type="hidden" name="min_alerts" value="{ma}">')
        + ("" if lim is None else f'<input type="hidden" name="limit" value="{lim}">')
        + ("" if not s.get("offset") else f'<input type="hidden" name="offset" value="{s["offset"]}">')
        + "</form>"
        + (
            ""
            if "q_filter" not in s
            else f"<p>matching: {html.escape(s['q_filter'])} &middot; "
            f'<a href="/fleet{esc_query(s.get("state_filter"), None, s.get("sort"), ma, lim)}">'
            "clear search</a></p>"
        )
        + (
            ""
            if "state_filter" not in s
            else (
                f"<p>showing state: {html.escape(s['state_filter'])} &middot; "
                f'<a href="/fleet{esc_query(None, s.get("q_filter"), s.get("sort"), ma, lim)}">'
                "all stores</a></p>"
            )
        )
        + (
            ""
            if ma is None
            else (
                f"<p>showing stores with at least {ma} active alerts &middot; "
                '<a href="/fleet'
                + esc_query(s.get("state_filter"), s.get("q_filter"), s.get("sort"), None, lim)
                + '">'
                "clear min alerts</a></p>"
            )
        )
        + (
            ""
            if lim is None
            else (
                f"<p>showing at most {lim} stores of {s.get('limit_total', lim)} &middot; "
                f'<a href="/fleet{esc_query(s.get("state_filter"), s.get("q_filter"), s.get("sort"), ma)}">'
                "clear limit</a></p>"
            )
        )
        + f"{freshness(s)}{backlog_line(s, limit)}{alerts_line(s)}{breach_line(s)}"
        f"<table><tr>{head}</tr>{''.join(rows)}</table>"
        f"<p>{totals}</p>{state_links(s)}{sort_links(s)}{min_alerts_links(s)}{limit_links(s)}{page_links(s)}"
    )


HEALTH_SCHEMA = "scs.fleet_health/1"


def privacy_breach(got: dict[str, Any] | None) -> list[Any]:
    """Store ids whose privacy_ok is False in the snapshot or live scrape; empty if there is none."""
    rows = got.get("stores") if got is not None else None
    return [r.get("store_id") for r in rows or [] if isinstance(r, dict) and r.get("privacy_ok") is False]


def health(
    got: dict[str, Any] | None, stale_after_s: float, snapshot_mode: bool
) -> tuple[int, dict[str, Any]]:
    """scs.fleet_health/1: 200 when the snapshot is present and fresh (a live scrape counts), else 503."""
    if not snapshot_mode:
        body: dict[str, Any] = {
            "ok": True,
            "stale": False,
            "age_s": 0.0,
            "store_count": len(got["stores"]) if got else 0,
        }
    elif got is None:
        body = {"ok": False, "stale": True, "age_s": None, "store_count": 0}
    else:
        body = {
            "ok": not got["stale"],
            "stale": got["stale"],
            "age_s": got["snapshot_age_s"],
            "store_count": len(got.get("stores", [])),
        }
    alerts = got.get("alerts") if snapshot_mode and got is not None else None
    body["active_alerts"] = len(alerts) if isinstance(alerts, list) else 0
    body["privacy_breach"] = privacy_breach(got)  # informational: a breach never changes the status code
    return (200 if body["ok"] else 503), {"schema": HEALTH_SCHEMA} | body | {"stale_after_s": stale_after_s}


def alerts_line(s: dict[str, Any]) -> str:
    """Active monitor alerts from the snapshot; empty when there are none or the view scraped live."""
    alerts = s.get("alerts") or []
    if not alerts:
        return ""
    items = ", ".join(f"{html.escape(str(a['store_id']))} {html.escape(str(a['key']))}" for a in alerts)
    return f'<p style="background:#ffebe9;padding:4px 8px">active alerts: {items}</p>'


def breach_line(s: dict[str, Any]) -> str:
    """Privacy-breach banner naming the stores with privacy_ok False; empty when there are none."""
    breach = privacy_breach(s)
    if not breach:
        return ""
    items = ", ".join(html.escape(str(x)) for x in breach)
    return f'<p style="background:#ffebe9;padding:4px 8px"><b>privacy breach:</b> {items}</p>'


def freshness(s: dict[str, Any]) -> str:
    """Snapshot age line, with a stale warning; empty for a live scrape."""
    if "snapshot_age_s" not in s:
        return ""
    warn = ' <b style="color:#cf222e">STALE: the monitor has not written recently</b>' if s["stale"] else ""
    return f"<p>snapshot age {s['snapshot_age_s']:.0f} s{warn}</p>"


ALERTS_PAGE = "/fleet/alerts"
ALERTS_API = "/api/fleet/alerts"
ALERTS_SCHEMA = "scs.fleet_alerts/1"


def alerts_report(
    got: dict[str, Any] | None, snapshot_mode: bool, store: str | None
) -> tuple[int, dict[str, Any]]:
    """Flat active alerts across stores, optionally one store, with breaches and freshness."""
    alerts = (got or {}).get("alerts") if snapshot_mode else None
    alerts = [a for a in alerts or [] if isinstance(a, dict)]
    breach = privacy_breach(got)
    if store is not None:
        alerts = [a for a in alerts if a.get("store_id") == store]
        breach = [b for b in breach if b == store]
    body = {
        "schema": ALERTS_SCHEMA,
        "snapshot_present": got is not None,
        "at": (got or {}).get("at"),
        "snapshot_age_s": got.get("snapshot_age_s") if snapshot_mode and got is not None else None,
        "stale": got is None or (snapshot_mode and bool(got.get("stale"))),
        "privacy_breach": breach,
        "count": len(alerts),
        "alerts": alerts,
    }
    return (200 if got is not None else 503), body | ({"store": store} if store is not None else {})


STORE_PAGE = "/fleet/stores/"
STORE_API = "/api/fleet/stores/"
STORE_SCHEMA = "scs.fleet_store/1"
DOWN = ("unreachable", "older", "unknown")


def store_detail(
    got: dict[str, Any] | None, snapshot_mode: bool, cfg: FleetConfig, store: str
) -> tuple[int, dict[str, Any]]:
    """One store's row, up flag and active alerts plus snapshot freshness; 404 if not configured."""
    if store not in {x.store_id for x in cfg.stores}:
        return 404, {"schema": STORE_SCHEMA, "error": f"unknown store {store}"}
    rows = [r for r in (got or {}).get("stores") or [] if isinstance(r, dict) and r.get("store_id") == store]
    row = rows[0] if rows else {}
    alerts = (got or {}).get("alerts") if snapshot_mode else None
    fresh = {
        "snapshot_present": got is not None,
        "at": (got or {}).get("at"),
        "snapshot_age_s": got.get("snapshot_age_s") if snapshot_mode and got is not None else None,
        "stale": got is None or (snapshot_mode and bool(got.get("stale"))),
    }
    body = {
        "schema": STORE_SCHEMA,
        "store_id": store,
        "state": row.get("state"),
        "up": bool(row) and row.get("state") not in DOWN,
        "privacy_ok": row.get("privacy_ok"),
        "open": row.get("open"),
        "cap_share": row.get("cap_share"),
        "oldest_open_age_s": row.get("oldest_open_age_s"),
        "alerts": [a for a in alerts or [] if isinstance(a, dict) and a.get("store_id") == store],
    } | fresh
    return (200 if got is not None else 503), body


def store_page(d: dict[str, Any], code: int, link: str) -> str:
    """The per-store drilldown as HTML from its API body; every store id, alert and field is HTML-escaped."""
    e = html.escape
    head = (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">'
        "<title>Store</title><style>body{font:14px system-ui;margin:2em}table{border-collapse:collapse}"
        "td,th{padding:4px 12px;border-bottom:1px solid #d0d7de;text-align:left}</style>"
        '<p><a href="/fleet">back to fleet</a></p>'
    )
    if code == 404:
        return head + f"<h1>Unknown store</h1><p>{e(str(d['error']))}</p>"
    n = len(d.get("alerts") or [])
    badge = f" ({n} active)" if n else ""
    nav = (
        f'<p><a href="/api/fleet/stores/{link}">JSON</a> &middot; '
        f'<a href="/fleet/alerts?store={link}">alerts triage{badge}</a> &middot; '
        f'<a href="/fleet/stores/{link}/alerts">store alerts</a> &middot; '
        f'<a href="/fleet/stores/{link}/alerts.csv">alerts CSV</a></p>'
    )
    if code == 503:
        return head + f"<h1>{e(str(d['store_id']))}</h1>{nav}<p>snapshot unavailable</p>"
    banner = ""
    if d["privacy_ok"] is False:
        banner = (
            '<p style="background:#ffebe9;padding:4px 8px"><b>PRIVACY BREACH</b>: privacy_ok is false</p>'
        )
    fresh = f"snapshot age {d['snapshot_age_s']:.0f} s" if d["snapshot_age_s"] is not None else "live scrape"
    if d["stale"]:
        fresh += ' <b style="color:#cf222e">STALE: the monitor has not written recently</b>'
    share, age = d["cap_share"], d["oldest_open_age_s"]
    figures = [
        ("state", str(d["state"])),
        ("up", "yes" if d["up"] else "no"),
        ("privacy", {True: "ok", False: "BREACH"}.get(d["privacy_ok"], "unknown")),
        ("open", "-" if d["open"] is None else str(d["open"])),
        ("fullest cap", "-" if share is None else f"{share * 100:.0f}%"),
        (
            "oldest open",
            "-" if age is None else f"{age / 86400:.1f}d" if age >= 86400 else f"{age / 3600:.1f}h",
        ),
    ]
    table = "".join(f"<tr><th>{k}</th><td>{e(v)}</td></tr>" for k, v in figures)
    alerts = "".join(
        f"<tr><td>{e(str(a.get('key')))}</td><td>{e(str(a.get('since')))}</td></tr>" for a in d["alerts"]
    )
    alerts = (
        f"<table><tr><th>alert</th><th>since</th></tr>{alerts}</table>"
        if alerts
        else "<p>no active alerts</p>"
    )
    return (
        head + f"<h1>{e(str(d['store_id']))}</h1>{nav}{banner}<p>{fresh}</p>"
        f"<table>{table}</table><h2>active alerts: {len(d['alerts'])}</h2>{alerts}"
    )


def alerts_page_html(d: dict[str, Any], code: int) -> str:
    """The alerts triage page as HTML from the alerts API body; every store id and alert field is escaped."""
    e = html.escape
    store = d.get("store")
    q_text = d.get("q_filter")
    params = (
        ([] if store is None else ["store=" + quote(str(store), safe="")])
        + ([] if "severity" not in d else ["severity=" + d["severity"]])
        + ([] if not q_text else ["q=" + quote(q_text, safe="")])
        + key_param(d)
        + ([] if "sort" not in d else ["sort=" + d["sort"]])
        + limit_param(d)
    )
    kept_off = params + ([f"offset={d['offset']}"] if d.get("offset") else [])
    keep_suffix = "?" + "&".join(kept_off) if kept_off else ""
    head = (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">'
        "<title>Fleet alerts</title><style>body{font:14px system-ui;margin:2em}"
        "table{border-collapse:collapse}"
        "td,th{padding:4px 12px;border-bottom:1px solid #d0d7de;text-align:left}</style>"
        '<p><a href="/fleet">back to fleet</a> &middot; '
        f'<a href="/api/fleet/alerts{e(keep_suffix)}">JSON</a> &middot; '
        f'<a href="/fleet/alerts.csv{e(keep_suffix)}">CSV</a></p><h1>Fleet alerts'
        + ("" if store is None else f": {e(str(store))}")
        + "</h1>"
    )
    if code == 400:
        msg = d.get("error", "unknown severity")
        return head + (
            "<p>unknown sort; use severity, oldest, newest or store_id</p>"
            if msg == "unknown sort"
            else "<p>unknown severity; use critical or warn</p>"
            if msg == "unknown severity"
            else "<p>invalid limit; use a positive integer</p>"
            if msg == "invalid limit"
            else "<p>invalid offset; use a non-negative integer</p>"
            if msg == "invalid offset"
            else "<p>empty key</p>"
        )
    if code == 503:
        return head + "<p>snapshot unavailable</p>"
    breach = ""
    if d["privacy_breach"]:
        names = ", ".join(e(str(b)) for b in d["privacy_breach"])
        breach = f'<p style="background:#ffebe9;padding:4px 8px"><b>PRIVACY BREACH</b>: {names}</p>'
    fresh = f"snapshot age {d['snapshot_age_s']:.0f} s" if d["snapshot_age_s"] is not None else "live scrape"
    if d["stale"]:
        fresh += ' <b style="color:#cf222e">STALE: the monitor has not written recently</b>'
    if not d["alerts"]:
        table = "<p>no active alerts</p>"
    else:
        rows = "".join(
            "<tr><td>"
            f'<a href="/fleet/stores/{quote(str(a.get("store_id")), safe="")}">'
            f"{e(str(a.get('store_id')))}</a>"
            f"</td><td>{e(str(a.get('key')))}</td><td>{e(str(a.get('since')))}</td></tr>"
            for a in d["alerts"]
        )
        table = f"<table><tr><th>store</th><th>alert</th><th>since</th></tr>{rows}</table>"
    strip = severity_links(d) if "severity_counts" in d else ""
    hidden = "".join(
        f'<input type="hidden" name="{k}" value="{e(str(v), quote=True)}">'
        for k, v in (
            ("store", store),
            ("severity", d.get("severity")),
            ("key", d.get("key_filter")),
            ("sort", d.get("sort")),
            ("limit", d.get("limit")),
            ("offset", d.get("offset") or None),
        )
        if v is not None
    )
    form = (
        '<form method="get" action="/fleet/alerts"><input type="search" name="q" placeholder="find alert"'
        f' value="{e(q_text or "", quote=True)}">{hidden}</form>'
    )
    clear = ""
    if q_text:
        kept = [x for x in params if not x.startswith("q=")]
        keep = "?" + "&".join(kept) if kept else ""
        clear = f'<p>matching: {e(q_text)} &middot; <a href="/fleet/alerts{e(keep)}">clear search</a></p>'
    sorts = alert_sort_links(d) if code == 200 else ""
    if code == 200:
        sorts += alert_limit_links(d, params)
    if "limit" in d and code == 200:
        kept_lim = [x for x in params if not x.startswith("limit=")]
        clear += (
            f"<p>showing at most {d['limit']} alerts of {d['limit_total']} &middot; "
            f'<a href="/fleet/alerts{html.escape("?" + "&".join(kept_lim) if kept_lim else "")}">'
            "clear limit</a></p>"
        )
    if "key_filter" in d:
        kept_key = [x for x in params if not x.startswith("key=")]
        clear += (
            f"<p>key: {e(d['key_filter'])} &middot; "
            f'<a href="/fleet/alerts{e("?" + "&".join(kept_key) if kept_key else "")}">clear key</a></p>'
        )
    pages = alert_page_links(d, params) if code == 200 else ""
    body = head + form + clear + breach + f"<p>{fresh}</p>{strip}{sorts}{pages}"
    return body + f"<h2>active alerts: {d['count']}</h2>" + table


ROLLUP_API = "/api/fleet/summary"
ROLLUP_SCHEMA = "scs.fleet_rollup/1"
OFFLINE = ("unreachable", "older", "unknown")
SEVERITY = {
    "privacy": "critical",
    "unreachable": "critical",
    "disk": "critical",
    "queue-cap": "warning",
    "queue-backlog": "warning",
    "fleet-backlog": "warning",
    "upload": "notice",
    "evicted": "notice",
    "standby": "notice",
}


def rollup(got: dict[str, Any] | None, snapshot_mode: bool) -> tuple[int, dict[str, Any]]:
    """Compact health and alert rollup for uptime and pager monitors; 503 when the snapshot is missing."""
    rows = [r for r in (got or {}).get("stores") or [] if isinstance(r, dict)]
    alerts = (got or {}).get("alerts") if snapshot_mode else None
    alerts = [a for a in alerts or [] if isinstance(a, dict)]
    by_sev = {"critical": 0, "warning": 0, "notice": 0}
    for a in alerts:
        by_sev[SEVERITY.get(str(a.get("key")), "warning")] += 1
    offline = sum(r.get("state") in OFFLINE for r in rows)
    degraded = sum(r.get("state") in ("warn", "critical") for r in rows)
    body = {
        "schema": ROLLUP_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017 (datetime.UTC needs 3.11; Jetson runs 3.10)
        "snapshot_present": got is not None,
        "snapshot_stale": got is None or (snapshot_mode and bool(got.get("stale"))),
        "stores_total": len(rows),
        "stores_ok": len(rows) - offline - degraded,
        "stores_degraded": degraded,
        "stores_offline": offline,
        "privacy_breach_stores": privacy_breach(got),
        "active_alerts_total": len(alerts),
        "alerts_by_severity": by_sev,
    }
    return (200 if got is not None else 503), body


ALERTS_CSV = "/fleet/alerts.csv"


def csv_cell(value: Any) -> str:
    """CSV cell text; a leading =, +, - or @ gets a ' prefix so spreadsheets never run it as a formula."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def alerts_csv(d: dict[str, Any]) -> str:
    """Active alerts from the alerts report as RFC-4180 CSV (store_id, key, since), formula-neutralized."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\r\n")
    w.writerow(["store_id", "key", "since"])
    for a in d["alerts"]:
        w.writerow([csv_cell(a.get(k)) for k in ("store_id", "key", "since")])
    return out.getvalue()


STORES_CSV = "/fleet/stores.csv"
STORE_COLUMNS = ("store_id", "state", "open", "cap_share", "oldest_open_age_s", "privacy_ok", "active_alerts")


def stores_csv(got: dict[str, Any], snapshot_mode: bool) -> str:
    """One formula-safe RFC-4180 CSV row per store: state, queue figures, privacy, active alert count."""
    alerts = got.get("alerts") if snapshot_mode else None
    alerts = [a for a in alerts or [] if isinstance(a, dict)]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\r\n")
    w.writerow(STORE_COLUMNS)
    for r in got.get("stores") or []:
        if isinstance(r, dict):
            n = sum(a.get("store_id") == r.get("store_id") for a in alerts)
            w.writerow([csv_cell(r.get(k)) for k in STORE_COLUMNS[:-1]] + [str(n)])
    return out.getvalue()


STATE_FILTERS = ("ok", "degraded", "offline", "breach")


def state_matches(r: dict[str, Any], state: str) -> bool:
    """Whether a store row is in the ?state= group: ok, degraded, offline, or privacy breach."""
    if state == "breach":
        return r.get("privacy_ok") is False
    if state == "offline":
        return r.get("state") in OFFLINE
    if state == "degraded":
        return r.get("state") in ("warn", "critical")
    return r.get("state") == "ok"


def filter_state(s: dict[str, Any], state: str) -> dict[str, Any]:
    """The summary with only the stores in the ?state= group, plus the group name as state_filter."""
    rows = [r for r in s.get("stores") or [] if isinstance(r, dict) and state_matches(r, state)]
    return s | {"stores": rows, "state_filter": state}


def filter_q(s: dict[str, Any], q: str | None) -> dict[str, Any]:
    """The summary with only the stores whose store_id contains q (case-insensitive), plus q as q_filter."""
    if not q:
        return s
    rows = [
        r
        for r in s.get("stores") or []
        if isinstance(r, dict) and q.casefold() in str(r.get("store_id")).casefold()
    ]
    return s | {"stores": rows, "q_filter": q}


ALERT_SORTS = ("severity", "oldest", "newest", "store_id")
LEVEL_RANK = {"critical": 0, "warning": 1, "notice": 2}


def alert_sort_query(path: str) -> tuple[str | None, bool]:
    """The ?sort= value on the alerts routes (None if absent) and whether it is one of ALERT_SORTS."""
    sort = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("sort", [])), None)
    return sort, sort is None or sort in ALERT_SORTS


def sort_alerts(d: dict[str, Any], sort: str | None) -> dict[str, Any]:
    """Order alerts by ?sort=: severity, oldest, newest or store; ties by store, key."""
    if sort is None or "alerts" not in d:
        return d

    def key(a: dict[str, Any]) -> tuple[Any, ...]:
        sid, k, since = str(a.get("store_id")), str(a.get("key")), a.get("since")
        if sort == "severity":
            return (LEVEL_RANK[SEVERITY.get(k, "warning")], sid, k)
        if sort in ("oldest", "newest") and isinstance(since, int | float) and not isinstance(since, bool):
            return (False, since if sort == "oldest" else -since, sid, k)
        if sort in ("oldest", "newest"):
            return (True, 0, sid, k)
        return (sid, k)

    return d | {"alerts": sorted(d["alerts"], key=key), "sort": sort}


def filter_alert_q(
    d: dict[str, Any], q: str | None, fields: tuple[str, ...] = ("store_id", "key")
) -> dict[str, Any]:
    """The alerts report keeping alerts whose fields contain q (case-insensitive), plus q_filter."""
    if not q:
        return d
    needle = q.casefold()
    alerts = [a for a in d["alerts"] if any(needle in str(a.get(k, "")).casefold() for k in fields)]
    return d | {"alerts": alerts, "count": len(alerts), "q_filter": q}


def key_query(path: str) -> tuple[str | None, bool]:
    """The ?key= exact alert key (None if absent) and whether it is non-empty."""
    key = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("key", [])), None)
    return key, key is None or key.strip() != ""


def filter_key(d: dict[str, Any], key: str | None) -> dict[str, Any]:
    """The alerts report with only alerts whose key equals ?key=, plus key_filter."""
    if key is None:
        return d
    alerts = [a for a in d["alerts"] if str(a.get("key")) == key]
    return d | {"alerts": alerts, "count": len(alerts), "key_filter": key}


def q_query(path: str) -> str | None:
    """The ?q= search text, stripped; None when absent or blank."""
    return next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("q", [])), "").strip() or None


SORTS = ("store_id", "state", "alerts", "age")
STATE_RANK = {"unreachable": 0, "older": 1, "unknown": 2, "critical": 3, "warn": 4, "ok": 5}


def sort_query(path: str) -> tuple[str | None, bool]:
    """The ?sort= value (None if absent) and whether it is one of SORTS."""
    sort = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("sort", [])), None)
    return sort, sort is None or sort in SORTS


def sort_stores(s: dict[str, Any], sort: str | None, snapshot_mode: bool) -> dict[str, Any]:
    """Order store rows by ?sort=: store_id, state worst-first, most alerts, or oldest open candidate."""
    if sort is None:
        return s
    rows = [r for r in s.get("stores") or [] if isinstance(r, dict)]
    alerts = s.get("alerts") if snapshot_mode else None
    alerts = [a for a in alerts or [] if isinstance(a, dict)]

    def key(r: dict[str, Any]) -> tuple[Any, ...]:
        sid = str(r.get("store_id"))
        if sort == "state":
            return (STATE_RANK.get(str(r.get("state")), 2), r.get("privacy_ok") is not False, sid)
        if sort == "alerts":
            return (-sum(a.get("store_id") == r.get("store_id") for a in alerts), sid)
        if sort == "age":
            age = r.get("oldest_open_age_s")
            if isinstance(age, int | float) and not isinstance(age, bool):
                return (False, -age, sid)
            return (True, 0, sid)
        return (sid,)

    return s | {"stores": sorted(rows, key=key), "sort": sort}


def esc_query(
    state: str | None,
    q: str | None,
    sort: str | None = None,
    min_alerts: int | None = None,
    limit: int | None = None,
) -> str:
    """fleet_query escaped for use inside an HTML href, keeping an active ?limit= cap."""
    return html.escape(with_limit(fleet_query(state, q, sort, min_alerts), limit), quote=False)


def fleet_query(
    state: str | None, q: str | None, sort: str | None = None, min_alerts: int | None = None
) -> str:
    """The ?state=&q=&sort=&min_alerts= suffix keeping active filters and sort."""
    pairs = ([("state", state)] if state else []) + ([("q", q)] if q else [])
    pairs += [("sort", sort)] if sort else []
    pairs += [("min_alerts", str(min_alerts))] if min_alerts is not None else []
    return "?" + "&".join(f"{k}={quote(v, safe='')}" for k, v in pairs) if pairs else ""


def with_limit(query: str, limit: int | None) -> str:
    """A /fleet query suffix with &limit= appended when a ?limit= cap is active."""
    if limit is None:
        return query
    return f"{query}&limit={limit}" if query else f"?limit={limit}"


def offset_query(path: str) -> tuple[int | None, bool]:
    """The ?offset= non-negative integer of stores to skip (None if absent) and whether it is valid."""
    raw = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("offset", [])), None)
    if raw is None:
        return None, True
    return (int(raw), True) if raw.isascii() and raw.isdigit() else (None, False)


def page_meta(d: dict[str, Any], key: str) -> dict[str, Any]:
    """A JSON body plus offset, limit, total (filtered count before paging) and has_more."""
    rows = d.get(key) or []
    off = d.get("offset") or 0
    total = d.get("offset_total", d.get("limit_total", len(rows)))
    meta = {"offset": off, "limit": d.get("limit"), "total": total, "has_more": off + len(rows) < total}
    return d | meta


def page_headers(d: dict[str, Any], key: str, path: str) -> list[tuple[str, str]]:
    """Pagination headers (X-Total-Count, X-Offset, X-Has-More, X-Limit when limited) for a paged body."""
    m = page_meta(d, key)
    out = [("X-Total-Count", str(m["total"])), ("X-Offset", str(m["offset"]))]
    out.append(("X-Has-More", "true" if m["has_more"] else "false"))
    if m["limit"] is not None:
        out.append(("X-Limit", str(m["limit"])))
    lim, off = m["limit"], m["offset"]
    if lim is None:
        return out
    links = []
    if off > 0:
        links.append(f'<{page_link(path, 0)}>; rel="first"')
        links.append(f'<{page_link(path, max(off - lim, 0))}>; rel="prev"')
    if m["has_more"]:
        links.append(f'<{page_link(path, off + lim)}>; rel="next"')
    if m["total"] > 0 and off + lim < m["total"]:
        links.append(f'<{page_link(path, ((m["total"] - 1) // lim) * lim)}>; rel="last"')
    return out + ([("Link", ", ".join(links))] if links else [])


def page_link(path: str, offset: int) -> str:
    """The request path and query with every parameter kept and offset replaced by the given offset."""
    parts = urlsplit(path)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "offset"]
    return f"{parts.path}?{urlencode(query + [('offset', str(offset))], quote_via=quote)}"


def apply_offset(s: dict[str, Any], n: int | None) -> dict[str, Any]:
    """The summary without the first n store rows after filtering and sorting, plus n as offset."""
    if not n:
        return s if n is None else s | {"offset": 0}
    rows = s.get("stores") or []
    return s | {"stores": rows[n:], "offset": n, "offset_total": len(rows)}


def with_offset(query: str, offset: int | None) -> str:
    """A /fleet query suffix with &offset= appended when a positive ?offset= is active."""
    if not offset:
        return query
    return f"{query}&offset={offset}" if query else f"?offset={offset}"


def page_links(s: dict[str, Any]) -> str:
    """Prev/next links stepping by ?limit= (or back to the start), keeping filters and sort."""
    off, lim = s.get("offset") or 0, s.get("limit")
    if not off and lim is None:
        return ""
    total = s.get("offset_total", s.get("limit_total", len(s.get("stores") or [])))
    base = with_limit(
        fleet_query(s.get("state_filter"), s.get("q_filter"), s.get("sort"), s.get("min_alerts_filter")), lim
    )
    parts = []
    if off:
        prev = max(off - lim, 0) if lim else 0
        parts.append(f'<a href="/fleet{html.escape(with_offset(base, prev), quote=False)}">prev</a>')
    if lim and off + lim < total:
        parts.append(f'<a href="/fleet{html.escape(with_offset(base, off + lim), quote=False)}">next</a>')
    shown_from = min(off + 1, total) if total else 0
    span = f"stores {shown_from}-{min(off + len(s.get('stores') or []), total)} of {total}"
    return f"<p>{span}" + (" &middot; " + " &middot; ".join(parts) if parts else "") + "</p>"


def limit_query(path: str) -> tuple[int | None, bool]:
    """The ?limit= positive integer cap on stores shown (None if absent) and whether it is valid."""
    raw = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("limit", [])), None)
    if raw is None:
        return None, True
    ok = raw.isascii() and raw.isdigit() and int(raw) > 0
    return (int(raw), True) if ok else (None, False)


def apply_limit(s: dict[str, Any], n: int | None) -> dict[str, Any]:
    """The summary with only the first n store rows after filtering and sorting, plus n as limit."""
    if n is None:
        return s
    rows = s.get("stores") or []
    return s | {"stores": rows[:n], "limit": n, "limit_total": len(rows)}


def limit_links(s: dict[str, Any]) -> str:
    """Strip of clickable ?limit= caps, keeping the active ?state=, ?q=, ?sort= and ?min_alerts=."""
    base = fleet_query(s.get("state_filter"), s.get("q_filter"), s.get("sort"), s.get("min_alerts_filter"))
    items = " &middot; ".join(
        f'<a href="/fleet{html.escape(with_limit(base, n), quote=False)}">'
        + (f"<b>{n}</b>" if s.get("limit") == n else str(n))
        + "</a>"
        for n in (1, 5, 10)
    )
    return f"<p>limit: {items}</p>"


def state_query(path: str) -> tuple[str | None, bool]:
    """The ?state= value (None if absent) and whether it is one of STATE_FILTERS."""
    state = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("state", [])), None)
    return state, state is None or state in STATE_FILTERS


def sort_links(s: dict[str, Any]) -> str:
    """Strip of clickable ?sort= orders, keeping the active ?state= and ?q= filters."""
    items = " &middot; ".join(
        '<a href="/fleet'
        + esc_query(s.get("state_filter"), s.get("q_filter"), o, s.get("min_alerts_filter"), s.get("limit"))
        + '">'
        + (f"<b>{o}</b>" if s.get("sort") == o else o)
        + "</a>"
        for o in SORTS
    )
    return f"<p>sort by: {items}</p>"


def min_alerts_query(path: str) -> tuple[int | None, bool]:
    """The ?min_alerts= non-negative integer (None if absent) and whether it is valid."""
    raw = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("min_alerts", [])), None)
    if raw is None:
        return None, True
    return (int(raw), True) if raw.isascii() and raw.isdigit() else (None, False)


def filter_min_alerts(s: dict[str, Any], n: int | None, snapshot_mode: bool) -> dict[str, Any]:
    """The summary with only stores having at least n active monitor alerts, plus n as min_alerts_filter."""
    if n is None:
        return s
    alerts = s.get("alerts") if snapshot_mode else None
    alerts = [a for a in alerts or [] if isinstance(a, dict)]
    rows = [
        r
        for r in s.get("stores") or []
        if isinstance(r, dict) and sum(a.get("store_id") == r.get("store_id") for a in alerts) >= n
    ]
    return s | {"stores": rows, "min_alerts_filter": n}


def min_alerts_links(s: dict[str, Any]) -> str:
    """Strip of clickable ?min_alerts= triage thresholds, keeping the active ?state=, ?q= and ?sort=."""
    items = " &middot; ".join(
        '<a href="/fleet'
        + esc_query(s.get("state_filter"), s.get("q_filter"), s.get("sort"), n, s.get("limit"))
        + '">'
        + (f"<b>{n}+</b>" if s.get("min_alerts_filter") == n else f"{n}+")
        + "</a>"
        for n in (1, 2, 3)
    )
    return f"<p>min alerts: {items}</p>"


def state_links(s: dict[str, Any]) -> str:
    """Summary strip of clickable ?state= filters, each with its store count over the rows shown."""
    rows = [r for r in s.get("stores") or [] if isinstance(r, dict)]
    items = " &middot; ".join(
        '<a href="/fleet'
        + esc_query(f, s.get("q_filter"), s.get("sort"), s.get("min_alerts_filter"), s.get("limit"))
        + '">'
        f"{f} {sum(state_matches(r, f) for r in rows)}</a>"
        for f in STATE_FILTERS
    )
    return f"<p>filter by state: {items}</p>"


SEVERITY_FILTERS = {"critical": "critical", "warn": "warning"}


def filter_severity(d: dict[str, Any], severity: str) -> dict[str, Any]:
    """The alerts report with only ?severity= alerts (critical or warn), recounted, plus severity."""
    level = SEVERITY_FILTERS[severity]
    alerts = [a for a in d["alerts"] if SEVERITY.get(str(a.get("key")), "warning") == level]
    return d | {"alerts": alerts, "count": len(alerts), "severity": severity}


def severity_query(path: str) -> tuple[str | None, bool]:
    """The ?severity= value (None if absent) and whether it is critical or warn."""
    sev = next(iter(parse_qs(urlsplit(path).query, keep_blank_values=True).get("severity", [])), None)
    return sev, sev is None or sev in SEVERITY_FILTERS


STORE_ALERT_SORTS = ("severity", "oldest", "newest")


def limit_param(d: dict[str, Any]) -> list[str]:
    """The limit=<n> query part when a ?limit= cap is active, else nothing."""
    return [] if "limit" not in d else [f"limit={d['limit']}"]


def alert_limit_links(d: dict[str, Any], params: list[str]) -> str:
    """Strip of clickable ?limit= caps for /fleet/alerts, keeping the other active filters and sort."""
    base = [x for x in params if not x.startswith("limit=")]
    items = []
    for n in (1, 5, 10):
        href = html.escape("/fleet/alerts?" + "&".join(base + [f"limit={n}"]))
        items.append(f'<a href="{href}">{f"<b>{n}</b>" if d.get("limit") == n else n}</a>')
    return "<p>limit: " + " &middot; ".join(items) + "</p>"


def skip_alerts(d: dict[str, Any], n: int | None) -> dict[str, Any]:
    """The alerts body without the first n alerts after filtering and sorting, plus n as offset."""
    if n is None:
        return d
    rest = d["alerts"][n:]
    return d | {"alerts": rest, "count": len(rest), "offset": n, "offset_total": len(d["alerts"])}


def alert_page_links(d: dict[str, Any], params: list[str], path: str = "/fleet/alerts") -> str:
    """The alerts X-Y of N line with prev/next links stepping by ?limit=, when paging is in use."""
    off, lim = d.get("offset") or 0, d.get("limit")
    if not off and lim is None:
        return ""
    total = d.get("offset_total", d.get("limit_total", len(d["alerts"])))
    base = [x for x in params if not x.startswith("offset=")]

    def href(o: int) -> str:
        q = "&".join(base + ([f"offset={o}"] if o else []))
        return html.escape(path + ("?" + q if q else ""))

    parts = []
    if off:
        parts.append(f'<a href="{href(max(off - lim, 0) if lim else 0)}">prev</a>')
    if lim and off + lim < total:
        parts.append(f'<a href="{href(off + lim)}">next</a>')
    start = min(off + 1, total) if total else 0
    span = f"alerts {start}-{min(off + len(d['alerts']), total)} of {total}"
    return f"<p>{span}" + (" &middot; " + " &middot; ".join(parts) if parts else "") + "</p>"


def cap_alerts(d: dict[str, Any], n: int | None) -> dict[str, Any]:
    """The alerts body with only the first n alerts after filtering and sorting, plus n as limit."""
    if n is None:
        return d
    return d | {
        "alerts": d["alerts"][:n],
        "count": min(n, len(d["alerts"])),
        "limit": n,
        "limit_total": len(d["alerts"]),
    }


def key_param(d: dict[str, Any]) -> list[str]:
    """The key=<key> query part when a ?key= filter is active, else nothing."""
    return [] if "key_filter" not in d else ["key=" + quote(str(d["key_filter"]), safe="")]


def alert_sort_links(
    d: dict[str, Any], path: str = "/fleet/alerts", sorts: tuple[str, ...] = ALERT_SORTS
) -> str:
    """Strip of clickable ?sort= orders for an alerts page, keeping active store, severity and q filters."""
    store = d.get("store") if path == "/fleet/alerts" else None
    base = [] if store is None else ["store=" + quote(str(store), safe="")]
    base += [] if "severity" not in d else ["severity=" + d["severity"]]
    base += [] if not d.get("q_filter") else ["q=" + quote(d["q_filter"], safe="")]
    base += key_param(d)
    base += limit_param(d)
    items = []
    for o in sorts:
        href = html.escape(path + "?" + "&".join(base + ["sort=" + o]))
        items.append(f'<a href="{href}">{f"<b>{o}</b>" if d.get("sort") == o else o}</a>')
    return "<p>sort by: " + " &middot; ".join(items) + "</p>"


def severity_links(d: dict[str, Any]) -> str:
    """Strip of clickable ?severity= filters (all, critical, warn) with counts, keeping ?store= if active."""
    store = d.get("store")
    base = [] if store is None else ["store=" + quote(str(store), safe="")]
    if d.get("q_filter"):
        base.append("q=" + quote(d["q_filter"], safe=""))
    base += key_param(d)
    if "sort" in d:
        base.append("sort=" + d["sort"])
    base += limit_param(d)
    counts = d["severity_counts"]

    def link(label: str, n: int, sev: str | None) -> str:
        q = "&".join(base + ([] if sev is None else ["severity=" + sev]))
        return f'<a href="/fleet/alerts{html.escape("?" + q if q else "")}">{label} {n}</a>'

    items = [link("all", d["severity_all"], None)]
    items += [link(sev, counts[sev], sev) for sev in SEVERITY_FILTERS]
    return "<p>filter by severity: " + " &middot; ".join(items) + "</p>"


def store_alerts_html(d: dict[str, Any]) -> str:
    """One store's alerts triage page: severity strip, alerts table, links to the store, JSON and CSV."""
    e = html.escape
    store = str(d["store"])
    link = quote(store, safe="")
    q_text = d.get("q_filter")
    params = (
        ([] if "severity" not in d else ["severity=" + d["severity"]])
        + ([] if not q_text else ["q=" + quote(q_text, safe="")])
        + key_param(d)
        + ([] if "sort" not in d else ["sort=" + d["sort"]])
        + limit_param(d)
    )
    kept_off = params + ([f"offset={d['offset']}"] if d.get("offset") else [])
    q = e("?" + "&".join(kept_off)) if kept_off else ""
    base = f"/fleet/stores/{link}/alerts"
    rows = "".join(
        f"<tr><td>{e(str(x.get('key')))}</td><td>{e(str(x.get('since')))}</td></tr>" for x in d["alerts"]
    )
    table = (
        f"<table><tr><th>alert</th><th>since</th></tr>{rows}</table>" if rows else "<p>no active alerts</p>"
    )
    counts = d["severity_counts"]

    kept = [x for x in params if not x.startswith("severity=")]

    def strip_link(label: str, n: int, level: str | None) -> str:
        parts = ([] if level is None else ["severity=" + level]) + kept
        return f'<a href="{e(base + ("?" + "&".join(parts) if parts else ""))}">{label} {n}</a>'

    strip = " &middot; ".join(
        [strip_link("all", d["severity_all"], None)] + [strip_link(k, counts[k], k) for k in SEVERITY_FILTERS]
    )
    breach = ""
    if d["privacy_breach"]:
        breach = (
            '<p style="background:#ffebe9;padding:4px 8px"><b>PRIVACY BREACH</b>: privacy_ok is false</p>'
        )
    fresh = f"snapshot age {d['snapshot_age_s']:.0f} s" if d["snapshot_age_s"] is not None else "live scrape"
    if d["stale"]:
        fresh += ' <b style="color:#cf222e">STALE: the monitor has not written recently</b>'
    hidden = "".join(
        f'<input type="hidden" name="{"key" if k == "key_filter" else k}" value="{e(str(d[k]), quote=True)}">'
        for k in ("severity", "key_filter", "sort", "limit")
        if k in d
    ) + (f'<input type="hidden" name="offset" value="{d["offset"]}">' if d.get("offset") else "")
    form = (
        f'<form method="get" action="{base}"><input type="search" name="q" placeholder="find alert"'
        f' value="{e(q_text or "", quote=True)}">{hidden}</form>'
    )
    clear = ""
    if q_text:
        kept_q = [x for x in params if not x.startswith("q=")]
        clear = (
            f"<p>matching: {e(q_text)} &middot; "
            f'<a href="{e(base + ("?" + "&".join(kept_q) if kept_q else ""))}">clear search</a></p>'
        )
    if "key_filter" in d:
        kept_key = [x for x in params if not x.startswith("key=")]
        clear += (
            f"<p>key: {e(d['key_filter'])} &middot; "
            f'<a href="{e(base + ("?" + "&".join(kept_key) if kept_key else ""))}">clear key</a></p>'
        )
    limit_part = ""
    if "limit" in d:
        kept_lim = [x for x in params if not x.startswith("limit=")]
        limit_part = (
            f"<p>showing at most {d['limit']} alerts of {d['limit_total']} &middot; "
            f'<a href="{e(base + ("?" + "&".join(kept_lim) if kept_lim else ""))}">clear limit</a></p>'
        )
    kept_caps = [x for x in params if not x.startswith("limit=")]
    caps = " &middot; ".join(
        f'<a href="{e(base + "?" + "&".join(kept_caps + [f"limit={n}"]))}">'
        + (f"<b>{n}</b>" if d.get("limit") == n else str(n))
        + "</a>"
        for n in (1, 5, 10)
    )
    return (
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30">'
        "<title>Store alerts</title><style>body{font:14px system-ui;margin:2em}"
        "table{border-collapse:collapse}"
        "td,th{padding:4px 12px;border-bottom:1px solid #d0d7de;text-align:left}</style>"
        f'<p><a href="/fleet/stores/{link}">back to store</a> &middot; <a href="/fleet">fleet</a> &middot; '
        f'<a href="/api/fleet/stores/{link}/alerts{q}">JSON</a> &middot; '
        f'<a href="/fleet/stores/{link}/alerts.csv{q}">CSV</a></p>'
        f"<h1>Alerts: {e(store)}</h1>{form}{clear}{breach}<p>{fresh}</p><p>filter by severity: {strip}</p>"
        f"{alert_sort_links(d, base, STORE_ALERT_SORTS)}<p>limit: {caps}</p>{limit_part}"
        f"{alert_page_links(d, params, base)}"
        f"<h2>active alerts: {d['count']}</h2>{table}"
    )


def make_handler(
    cfg: FleetConfig, snap: Path | None = None, stale_after_s: float | None = None
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        head_only = False

        def do_HEAD(self) -> None:  # noqa: N802 (http.server API)
            """HEAD on the six paginated CSV and JSON endpoints: the GET status and headers, no body."""
            path = self.path.split("?", 1)[0]
            store_alerts = path.startswith(STORE_API) and path.endswith("/alerts")
            store_csv = path.startswith(STORE_PAGE) and path.endswith("/alerts.csv")
            if (
                path not in ("/api/fleet", ALERTS_API, ALERTS_CSV, STORES_CSV)
                and not store_alerts
                and not store_csv
            ):
                self.send_error(501, "Unsupported method ('HEAD')")
                return
            self.head_only = True
            try:
                self.do_GET()
            finally:
                self.head_only = False

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            path = self.path.split("?", 1)[0]
            extra: list[tuple[str, str]] = []
            attachment = ""
            alerts_api = path == ALERTS_API
            alerts_page = path == ALERTS_PAGE
            rollup_api = path == ROLLUP_API
            alerts_csv_req = path == ALERTS_CSV
            stores_csv_req = path == STORES_CSV
            store_alerts_api = path.startswith(STORE_API) and path.endswith("/alerts")
            drill = path.startswith(STORE_API) and not store_alerts_api
            store_csv = path.startswith(STORE_PAGE) and path.endswith("/alerts.csv")
            store_alerts_page = path.startswith(STORE_PAGE) and path.endswith("/alerts")
            html_drill = path.startswith(STORE_PAGE) and not store_csv and not store_alerts_page
            if (
                path not in ("/", "/fleet", "/api/fleet", "/healthz", "/metrics")
                and not drill
                and not html_drill
                and not store_csv
                and not store_alerts_api
                and not store_alerts_page
                and not alerts_api
                and not alerts_page
                and not rollup_api
                and not alerts_csv_req
                and not stores_csv_req
            ):
                self.send_error(404)
                return
            got = (
                fleet_summary.scrape(cfg.stores, http_json)
                if snap is None
                else snapshot(snap, stale_after_s or 2 * cfg.poll_s)
            )
            s: dict[str, Any] = got if got is not None else {"error": "snapshot unavailable"}
            code = 200 if got is not None else 503
            if path == "/healthz":
                code, h = health(got, stale_after_s or 2 * cfg.poll_s, snap is not None)
                ctype, body = "application/json", json.dumps(h)
            elif path == "/metrics":
                from scs.site import fleet_metrics  # lazy: fleet_metrics imports this module

                code = 200  # always scrapable; a missing or stale snapshot is reported as gauges
                ctype, body = fleet_metrics.CONTENT_TYPE, fleet_metrics.render(got, snap is not None)
            elif path == "/api/fleet":
                state, ok = state_query(self.path)
                if got is not None:
                    s = s | {"privacy_breach": privacy_breach(got)}
                    if state is not None and ok:
                        s = filter_state(s, state)
                    s = filter_q(s, q_query(self.path))
                sort, sort_ok = sort_query(self.path)
                ma, ma_ok = min_alerts_query(self.path)
                if got is not None:
                    s = filter_min_alerts(s, ma if ma_ok else None, snap is not None)
                if got is not None and ok and sort_ok:
                    s = sort_stores(s, sort, snap is not None)
                if not ok:
                    code = 400
                    s = {"error": "unknown state", "allowed": list(STATE_FILTERS)}
                elif not sort_ok:
                    code = 400
                    s = {"error": "unknown sort", "allowed": list(SORTS)}
                elif not ma_ok:
                    code = 400
                    s = {"error": "invalid min_alerts"}
                lim, lim_ok = limit_query(self.path)
                if not lim_ok and code == 200:
                    code = 400
                    s = {"error": "invalid limit"}
                elif got is not None and code == 200:
                    s = apply_limit(apply_offset(s, offset_query(self.path)[0]), lim)
                off_ok = offset_query(self.path)[1]
                if not off_ok and code == 200:
                    code = 400
                    s = {"error": "invalid offset"}
                if code == 200:
                    s = page_meta(s, "stores")
                    extra = page_headers(s, "stores", self.path)
                ctype, body = "application/json", json.dumps(s)
            elif rollup_api:
                code, d = rollup(got, snap is not None)
                ctype, body = "application/json", json.dumps(d)
            elif stores_csv_req:
                state, ok = state_query(self.path)
                sort, sort_ok = sort_query(self.path)
                ma, ma_ok = min_alerts_query(self.path)
                lim, lim_ok = limit_query(self.path)
                off, off_ok = offset_query(self.path)
                if not ok or not sort_ok or not ma_ok or not lim_ok or not off_ok:
                    msg = "unknown state" if not ok else "unknown sort"
                    msg = msg if not ok or not sort_ok else "invalid min_alerts"
                    msg = msg if not ok or not sort_ok or not ma_ok else "invalid limit"
                    bad_before = not ok or not sort_ok or not ma_ok or not lim_ok
                    msg = msg if bad_before else "invalid offset"
                    code, ctype, body = 400, "text/plain; charset=utf-8", msg + "\r\n"
                else:
                    src = got if state is None or got is None else filter_state(got, state)
                    src = None if src is None else filter_q(src, q_query(self.path))
                    src = None if src is None else filter_min_alerts(src, ma, snap is not None)
                    src = None if src is None else sort_stores(src, sort, snap is not None)
                    src = None if src is None else apply_offset(src, off)
                    src = None if src is None else apply_limit(src, lim)
                    ctype = "text/csv; charset=utf-8"
                    body = (
                        stores_csv(src, snap is not None) if src is not None else "snapshot unavailable\r\n"
                    )
                    if src is not None:
                        extra = page_headers(src, "stores", self.path)
                        attachment = "stores.csv"
            elif alerts_api or alerts_page or alerts_csv_req:
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                store = next(iter(query.get("store", [])), None)
                code, d = alerts_report(got, snap is not None, store)
                sev, sev_ok = severity_query(self.path)
                a_sort, a_sort_ok = alert_sort_query(self.path)
                key, key_ok = key_query(self.path)
                if not sev_ok:
                    code = 400
                    d = {"error": "unknown severity", "allowed": list(SEVERITY_FILTERS)}
                elif not a_sort_ok:
                    sev_ok = False
                    code = 400
                    d = {"error": "unknown sort", "allowed": list(ALERT_SORTS)}
                elif not key_ok:
                    sev_ok = False
                    code = 400
                    d = {"error": "empty key"}
                if sev_ok:
                    d = filter_key(filter_alert_q(d, q_query(self.path)), key)
                    levels = [SEVERITY.get(str(x.get("key")), "warning") for x in d["alerts"]]
                    counts = {"critical": levels.count("critical"), "warn": levels.count("warning")}
                    d = d | {"severity_counts": counts, "severity_all": len(d["alerts"])}
                if sev is not None and sev_ok:
                    d = filter_severity(d, sev)
                if sev_ok:
                    d = sort_alerts(d, a_sort)
                lim, lim_ok = limit_query(self.path)
                if not lim_ok and sev_ok:
                    sev_ok = False
                    code = 400
                    d = {"error": "invalid limit"}
                elif sev_ok and code == 200:
                    d = cap_alerts(skip_alerts(d, offset_query(self.path)[0]), lim)
                if not offset_query(self.path)[1] and sev_ok:
                    sev_ok = False
                    code = 400
                    d = {"error": "invalid offset"}
                if alerts_api:
                    if code == 200:
                        d = page_meta(d, "alerts")
                        extra = page_headers(d, "alerts", self.path)
                    ctype, body = "application/json", json.dumps(d)
                elif not sev_ok:
                    ctype, body = "text/plain; charset=utf-8", d["error"] + "\n"
                elif alerts_csv_req:
                    ctype = "text/csv; charset=utf-8"
                    body = alerts_csv(d) if code == 200 else "snapshot unavailable\r\n"
                    extra = page_headers(d, "alerts", self.path) if code == 200 else []
                    attachment = "alerts.csv" if code == 200 else ""
                else:
                    ctype, body = "text/html; charset=utf-8", alerts_page_html(d, code)
            elif drill:
                code, d = store_detail(got, snap is not None, cfg, unquote(path[len(STORE_API) :]))
                ctype, body = "application/json", json.dumps(d)
            elif store_alerts_api or store_csv or store_alerts_page:
                api = store_alerts_api
                pre = STORE_API if api else STORE_PAGE
                suf = "/alerts" if api or store_alerts_page else "/alerts.csv"
                store = unquote(path[len(pre) : -len(suf)])
                sev, sev_ok = severity_query(self.path)
                a_sort, a_sort_ok = alert_sort_query(self.path)
                a_sort_ok = a_sort_ok and a_sort != "store_id"
                key, key_ok = key_query(self.path)
                known = {x.store_id for x in cfg.stores} | {
                    r.get("store_id") for r in (got or {}).get("stores") or [] if isinstance(r, dict)
                }
                plain = (
                    "application/json"
                    if api
                    else "text/html; charset=utf-8"
                    if store_alerts_page
                    else "text/plain; charset=utf-8"
                )
                problem = (
                    (400, "unknown severity")
                    if not sev_ok
                    else (400, "unknown sort")
                    if not a_sort_ok
                    else (400, "empty key")
                    if not key_ok
                    else (400, "invalid limit")
                    if not limit_query(self.path)[1]
                    else (400, "invalid offset")
                    if not offset_query(self.path)[1]
                    else (503, "snapshot unavailable")
                    if got is None
                    else (404, "unknown store")
                    if store not in known
                    else None
                )
                if problem:
                    code = problem[0]
                    ctype = plain
                    if api:
                        body = json.dumps({"error": problem[1]})
                    elif store_alerts_page:
                        body = f"<p>{problem[1]}</p>"
                    else:
                        body = problem[1] + "\n"
                else:
                    code, d = alerts_report(got, snap is not None, store)
                    d = filter_key(filter_alert_q(d, q_query(self.path), ("key",)), key)
                    levels = [SEVERITY.get(str(x.get("key")), "warning") for x in d["alerts"]]
                    counts = {"critical": levels.count("critical"), "warn": levels.count("warning")}
                    d = d | {"severity_counts": counts, "severity_all": len(d["alerts"]), "store": store}
                    if sev is not None:
                        d = filter_severity(d, sev)
                    d = sort_alerts(d, a_sort)
                    d = cap_alerts(skip_alerts(d, offset_query(self.path)[0]), limit_query(self.path)[0])
                    if api:
                        ctype, body = "application/json", json.dumps(page_meta(d, "alerts"))
                        extra = page_headers(d, "alerts", self.path)
                    elif store_alerts_page:
                        ctype, body = "text/html; charset=utf-8", store_alerts_html(d)
                    else:
                        ctype, body = "text/csv; charset=utf-8", alerts_csv(d)
                        extra = page_headers(d, "alerts", self.path)
                        safe = "".join(
                            c if c.isascii() and (c.isalnum() or c in "-_.") else "_" for c in store
                        )
                        attachment = f"{safe}-alerts.csv"
            elif html_drill:
                store = unquote(path[len(STORE_PAGE) :])
                code, d = store_detail(got, snap is not None, cfg, store)
                ctype, body = "text/html; charset=utf-8", store_page(d, code, quote(store, safe=""))
            else:
                state, ok = state_query(self.path)
                sort, sort_ok = sort_query(self.path)
                if not ok:
                    code = 400
                    body = "<p>unknown state; use ok, degraded, offline or breach</p>"
                elif not sort_ok:
                    code = 400
                    body = "<p>unknown sort; use store_id, state, alerts or age</p>"
                elif not min_alerts_query(self.path)[1]:
                    code = 400
                    body = "<p>invalid min_alerts; use a non-negative integer</p>"
                elif not limit_query(self.path)[1]:
                    code = 400
                    body = "<p>invalid limit; use a positive integer</p>"
                elif not offset_query(self.path)[1]:
                    code = 400
                    body = "<p>invalid offset; use a non-negative integer</p>"
                elif code == 200:
                    shown = filter_q(s if state is None else filter_state(s, state), q_query(self.path))
                    shown = filter_min_alerts(shown, min_alerts_query(self.path)[0], snap is not None)
                    shown = sort_stores(shown, sort, snap is not None)
                    shown = apply_offset(shown, offset_query(self.path)[0])
                    body = page(apply_limit(shown, limit_query(self.path)[0]), cfg.fleet_backlog_warn)
                else:
                    body = "<p>snapshot unavailable</p>"
                ctype = "text/html; charset=utf-8"
            data = body.encode()
            if extra and code == 200:
                etag = '"' + hashlib.sha256(fleet_etag_basis(body, ctype)).hexdigest()[:16] + '"'
                extra = extra + [("ETag", etag)]
                if etag_matches(self.headers.get("If-None-Match"), etag):
                    code, data, self.head_only = 304, b"", True
            html_etag = None
            probe = path in ("/healthz", "/metrics") and code in (200, 503)
            if probe or (not extra and code == 200 and ctype.startswith("text/html")):
                basis = fleet_probe_etag_basis(body, path) if probe else fleet_html_etag_basis(body)
                html_etag = '"' + hashlib.sha256(basis).hexdigest()[:16] + '"'
                if etag_matches(self.headers.get("If-None-Match"), html_etag):
                    code, data, self.head_only = 304, b"", True
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache" if extra or html_etag else "no-store")
            for name, value in extra:
                self.send_header(name, value)
            if html_etag:
                self.send_header("ETag", html_etag)
            if attachment and code == 200:
                self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.end_headers()
            if not self.head_only:
                self.wfile.write(data)

        def do_OPTIONS(self) -> None:  # noqa: N802 (http.server API)
            """204 with Allow: GET, HEAD, OPTIONS on the six paginated endpoints; 501 elsewhere."""
            path = self.path.split("?", 1)[0]
            store_alerts = path.startswith(STORE_API) and path.endswith("/alerts")
            store_csv = path.startswith(STORE_PAGE) and path.endswith("/alerts.csv")
            if (
                path not in ("/api/fleet", ALERTS_API, ALERTS_CSV, STORES_CSV)
                and not store_alerts
                and not store_csv
            ):
                self.send_error(501, "Unsupported method ('OPTIONS')")
                return
            self.send_response(204)
            self.send_header("Allow", "GET, HEAD, OPTIONS")
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def method_not_allowed(self) -> None:
            """405 with Allow: GET, HEAD, OPTIONS on the six paginated endpoints; 501 elsewhere, as before."""
            path = self.path.split("?", 1)[0]
            store_alerts = path.startswith(STORE_API) and path.endswith("/alerts")
            store_csv = path.startswith(STORE_PAGE) and path.endswith("/alerts.csv")
            six = ("/api/fleet", ALERTS_API, ALERTS_CSV, STORES_CSV)
            if path not in six and not store_alerts and not store_csv:
                self.send_error(501, f"Unsupported method ({self.command!r})")
                return
            api = path.startswith("/api/")
            data = json.dumps({"error": "method not allowed"}).encode() if api else b"method not allowed\n"
            self.send_response(405)
            self.send_header("Allow", "GET, HEAD, OPTIONS")
            self.send_header("Content-Type", "application/json" if api else "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        do_POST = do_PUT = do_DELETE = do_PATCH = method_not_allowed

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            """Unknown /api/ routes and unsupported methods there answer JSON, not the HTML error page."""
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
            """Every response carries X-Content-Type-Options: nosniff so browsers never MIME-sniff it."""
            send_security_headers(self)
            send_default_no_store(self)
            super().end_headers()

        def log_message(self, *_: Any) -> None:
            pass

    return Handler


def serve(
    cfg: FleetConfig,
    stop: threading.Event,
    host: str = "127.0.0.1",
    port: int = 8090,
    snapshot: Path | None = None,
    stale_after_s: float | None = None,
) -> ThreadingHTTPServer:
    """Start the fleet view on a daemon thread; it shuts down when `stop` is set."""
    srv = ThreadingHTTPServer((host, port), make_handler(cfg, snapshot, stale_after_s))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def stopper() -> None:
        stop.wait()
        srv.shutdown()

    threading.Thread(target=stopper, daemon=True).start()
    return srv
