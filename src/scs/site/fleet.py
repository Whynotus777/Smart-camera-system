"""Central fleet monitor: scrapes every store's /healthz and /api/status (over the VPN) and alerts once
when a camera stays down past `down_after_s` (1 min), a store stays unreachable that long, or a
disk passes `disk_max_pct`, then once more when it clears, so a dead camera is caught in minutes without
paging on every blip.

When each problem started and which alerts went out persist in a small JSON state file, so restarting
the monitor neither re-pages nor forgets a camera that is already down. Alerts go to stdout, an
append-only JSONL log and, if the env var named by `webhook_env` is set, a Slack-compatible webhook.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from scs.site import fleet_summary

Fetch = Callable[[str], tuple[int, dict]]  # url -> (http status, json body)


class FleetStore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    store_id: str
    url: str  # status base URL on the VPN, e.g. http://store-zero.tailnet:8780
    standby_url: str | None = None  # its warm standby box's status URL (standby.py), if it has one


class FleetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stores: list[FleetStore] = Field(min_length=1)
    down_after_s: float = Field(default=60, gt=0)  # camera down or store unreachable this long -> alert
    disk_max_pct: float = Field(default=85, gt=0, lt=100)
    poll_s: float = Field(default=30, gt=0)  # a dead box pages within down_after_s + poll_s
    state_path: Path = Path("/var/lib/scs-fleet/state.json")
    alert_log: Path = Path("/var/lib/scs-fleet/alerts.jsonl")
    fleet_backlog_warn: int | None = Field(default=100, ge=1)  # open items across all stores; null disables
    summary_path: Path | None = None  # if set, each poll writes its scs.fleet_summary/1 JSON here atomically
    webhook_env: str = "SCS_FLEET_WEBHOOK"  # env var holding a Slack-compatible incoming webhook URL

    @classmethod
    def load(cls, path: str | Path) -> FleetConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


def http_json(url: str, timeout_s: float = 5.0) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as r:  # noqa: S310 (configured VPN URLs)
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:  # /healthz answers 503 with a JSON body when something is down
        return e.code, json.load(e)


def problems(
    cfg: FleetConfig, store: FleetStore, fetch: Fetch, scraped: list | None = None
) -> dict[str, str]:
    """What is wrong with one store right now: key -> description. scraped, if given, receives the /healthz
    body (None when unreachable), so a caller can reuse the one response."""
    try:
        _, health = fetch(store.url + "/healthz")
        if scraped is not None:
            scraped.append(health)
        _, status = fetch(store.url + "/api/status")
    except (OSError, ValueError) as e:
        if scraped is not None:
            scraped.append(None)
        return {"unreachable": primary_down(store, fetch, e)}
    out: dict[str, str] = {}
    if store.standby_url and standby_state(store, fetch) is None:  # no spare: the next failure loses footage
        out["standby-unreachable"] = "standby box unreachable (the primary is fine)"
    out |= {f"camera:{cam}": f"{cam} down" for cam in health.get("down", [])}
    if (used := status.get("disk", {}).get("used_pct", 0)) > cfg.disk_max_pct:
        out["disk"] = f"disk {used}% used (limit {cfg.disk_max_pct:g}%)"
    if (q := health.get("queue")) is not None:  # absent on stores older than the queue fields
        if q.get("cap") in ("warn", "critical"):
            out["queue-cap"] = f"labelling queue {q['cap']}: fullest camera {q['cap_share']:.0%} of the cap"
        if q.get("backlog") == "warn":
            out["queue-backlog"] = f"{q['open']} labelling candidates wait for a label"
    if health.get("privacy_ok") is False:
        out["privacy"] = "privacy invariant broken: blur before upload is not enforced"
    paged = ("upload", "evicted", "standby")  # alerts that lose no footage but need a person
    out.update({a["key"]: a["text"] for a in status.get("alerts", []) if a["key"] in paged})
    return out


def standby_state(store: FleetStore, fetch: Fetch) -> dict | None:
    """The standby box's `standby` status section ({} if it has none), or None if it does not answer."""
    try:
        return fetch((store.standby_url or "") + "/api/status")[1].get("standby") or {}
    except (OSError, ValueError):
        return None


def primary_down(store: FleetStore, fetch: Fetch, error: Exception) -> str:
    """The page text for an unreachable primary: what the standby, if the store has one, is doing about it."""
    what = f"status endpoint unreachable ({type(error).__name__})"
    if not store.standby_url:
        return what
    sb = standby_state(store, fetch)
    if sb is None:
        return f"both down: primary and standby unreachable ({type(error).__name__})"
    if sb.get("state") == "active":
        return "primary down, standby recording"
    return f"primary down and the standby is not recording ({sb.get('state', 'no standby role running')})"


class Monitor:
    def __init__(self, cfg: FleetConfig, fetch: Fetch = http_json,
                 send: Callable[[dict], None] | None = None):
        self.cfg, self.fetch, self.send = cfg, fetch, send or self.deliver
        st = json.loads(cfg.state_path.read_text()) if cfg.state_path.is_file() else {}
        self.since: dict[str, float] = st.get("since", {})  # "<store>|<key>" -> first seen
        self.alerted: set[str] = set(st.get("alerted", []))
        self.summary: dict | None = st.get("summary")

    def _due(self, key: str, now: float) -> bool:
        return key.endswith("|disk") or now - self.since[key] >= self.cfg.down_after_s

    def step(self, now: float | None = None) -> list[dict]:
        """One scrape of every store; returns the alerts it sent."""
        now = now or time.time()
        sent = []
        rows = []
        for store in self.cfg.stores:
            scraped: list = []
            current = {
                f"{store.store_id}|{k}": v for k, v in problems(self.cfg, store, self.fetch, scraped).items()
            }
            rows.append(fleet_summary.row(store.store_id, scraped[0] if scraped else None))
            for key, what in current.items():
                self.since.setdefault(key, now)
                if key not in self.alerted and self._due(key, now):
                    mins = (now - self.since[key]) / 60
                    sent.append({"ts": now, "store_id": store.store_id, "key": key.split("|", 1)[1],
                                 "state": "firing", "text": f"🔴 {store.store_id}: {what} ({mins:.0f} min)"})
                    self.alerted.add(key)
            for key in [k for k in self.since if k.startswith(f"{store.store_id}|") and k not in current]:
                if key in self.alerted:
                    what = key.split("|", 1)[1]
                    sent.append({"ts": now, "store_id": store.store_id, "key": what, "state": "resolved",
                                 "text": f"✅ {store.store_id}: {what.removeprefix('camera:')} ok again"})
                    self.alerted.discard(key)
                del self.since[key]
        for alert in sent:
            self.send(alert)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        self.summary = fleet_summary.summarize(rows, stamp)
        fleet_alert = self._fleet_backlog(now)
        if fleet_alert is not None:
            self.send(fleet_alert)
            sent.append(fleet_alert)
        print(fleet_summary.table(self.summary), flush=True)
        self._save()
        return sent

    def _fleet_backlog(self, now: float) -> dict | None:
        """Fires once when open items across all stores reach fleet_backlog_warn, again when they drop."""
        key, limit = "fleet-backlog", self.cfg.fleet_backlog_warn
        total = self.summary["total_open"] if self.summary else 0
        stores = self.summary["stores"] if self.summary else []
        held = key in self.alerted and any(r["state"] == "unreachable" for r in stores)
        if limit is not None and (total >= limit or held):
            self.since.setdefault(key, now)
            if key not in self.alerted:
                self.alerted.add(key)
                return {"ts": now, "store_id": "fleet", "key": "fleet-backlog", "state": "firing",
                        "text": f"🔴 fleet: {total} open labelling items across all stores (limit {limit})"}
        elif key in self.since:
            del self.since[key]
            if key in self.alerted:
                self.alerted.discard(key)
                return {"ts": now, "store_id": "fleet", "key": "fleet-backlog", "state": "resolved",
                        "text": "✅ fleet: open labelling items back under the fleet limit"}
        return None

    def _save(self) -> None:
        p = self.cfg.state_path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        state = {"since": self.since, "alerted": sorted(self.alerted), "summary": self.summary}
        tmp.write_text(json.dumps(state))
        os.replace(tmp, p)
        if out := self.cfg.summary_path:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            snap = (self.summary or {}) | {"fleet_backlog": self.backlog_state(), "poll_s": self.cfg.poll_s,
                                          "alerts": self.active_alerts()}
            tmp.write_text(json.dumps(snap))
            os.replace(tmp, out)

    def backlog_state(self) -> str:
        """off (disabled), firing, held (firing but kept open because a store is unreachable), or ok."""
        if self.cfg.fleet_backlog_warn is None:
            return "off"
        if "fleet-backlog" not in self.alerted:
            return "ok"
        stores = self.summary["stores"] if self.summary else []
        low = self.summary is not None and self.summary["total_open"] < self.cfg.fleet_backlog_warn
        return "held" if low and any(r["state"] == "unreachable" for r in stores) else "firing"

    def active_alerts(self) -> list[dict]:
        """Alerts that have fired and not yet resolved, sorted; a store is "<store>|<key>" in the state."""
        return [
            {"store_id": k.split("|", 1)[0] if "|" in k else "fleet", "key": k.split("|", 1)[-1],
             "since": self.since.get(k)}
            for k in sorted(self.alerted)
        ]

    def deliver(self, alert: dict) -> None:
        print(alert["text"], flush=True)
        self.cfg.alert_log.parent.mkdir(parents=True, exist_ok=True)
        with self.cfg.alert_log.open("a") as fh:
            fh.write(json.dumps(alert, ensure_ascii=False) + "\n")
        if hook := os.environ.get(self.cfg.webhook_env):
            req = urllib.request.Request(hook, data=json.dumps({"text": alert["text"]}).encode(),  # noqa: S310
                                         headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=10).close()  # noqa: S310
            except OSError as e:
                print(f"[fleet] webhook failed: {type(e).__name__}", flush=True)  # the JSONL log still has it


def run(cfg: FleetConfig, stop: threading.Event) -> None:
    mon = Monitor(cfg)
    while not stop.is_set():
        mon.step()
        stop.wait(cfg.poll_s)
