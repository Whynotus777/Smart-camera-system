"""Prometheus text (format 0.0.4) of the status snapshot, served at GET /metrics.

A fleet then scrapes numbers and alerts on rules instead of parsing /api/status. It is a pure function of what
status.collect already returns, so it adds no load to recording or inference. Every sample has the store id;
gauges only, and a None value is left out rather than faked as 0.
"""

from __future__ import annotations

from typing import Any

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _esc(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class _Out:
    def __init__(self, store: str) -> None:
        self.store = store
        self.lines: list[str] = []
        self.seen: set[str] = set()

    def gauge(self, name: str, help_: str, value: Any, kind: str = "gauge", **labels: Any) -> None:
        if value is None:
            return
        if name not in self.seen:
            self.seen.add(name)
            self.lines += [f"# HELP {name} {help_}", f"# TYPE {name} {kind}"]
        lab = ",".join(f'{k}="{_esc(v)}"' for k, v in {"store": self.store, **labels}.items())
        self.lines.append(f"{name}{{{lab}}} {float(value):g}")


def render(s: dict[str, Any]) -> str:
    o = _Out(s["store_id"])
    g = o.gauge
    g(
        "scs_store_healthy",
        "1 when every camera is fresh and clocks are within 1 s (the /healthz answer).",
        s["healthy"],
    )
    g("scs_alerts", "Alerts that need a person.", len(s["alerts"]))
    for a in s["alerts"]:
        g("scs_alert_active", "1 for each alert that is firing, by key.", 1, key=a["key"])
    g("scs_live_snapshot_age_seconds", "Age of the live role's snapshot.", s["live_snapshot_age_s"])
    d, c = s["disk"], s["clock"]
    g("scs_disk_used_percent", "Store disk used.", d["used_pct"])
    g("scs_disk_free_bytes", "Store disk free.", d["free_gb"] * 1e9)
    g("scs_disk_evict_above_percent", "Used percent past which footage is evicted.", d["evict_above_pct"])
    g("scs_clock_ntp_offset_seconds", "Box clock offset from NTP.", c["ntp_offset_s"])
    g("scs_clock_ntp_synced", "1 when chrony reports the box clock as synced.", c["ntp_synced"])
    for cam in s["cameras"]:
        k = {"camera": cam["camera_id"]}
        g("scs_camera_up", "1 when the camera records and decodes fresh frames.", cam["ok"], **k)
        g("scs_camera_recording_age_seconds", "Age of the newest segment.", cam["recording_age_s"], **k)
        g("scs_camera_decode_fps", "Frames per second the live role decodes.", cam["decode_fps"], **k)
        g("scs_camera_reconnects", "RTSP reconnects since the live role started.", cam["reconnects"], **k)
        g(
            "scs_camera_reconnects_total",
            "RTSP reconnects since the live role started.",
            cam["reconnects"],
            "counter",
            **k,
        )
        g(
            "scs_camera_decode_errors_total",
            "Ingest errors since the live role started.",
            cam.get("errors"),
            "counter",
            **k,
        )
        g(
            "scs_camera_frames_dropped_total",
            "Frames dropped by the ingest queue since the live role began.",
            cam.get("dropped"),
            "counter",
            **k,
        )
        g("scs_camera_clock_drift_seconds", "Camera clock minus box clock.", cam["clock_drift_s"], **k)
        for typ, n in (cam["events_1h"] or {}).items():
            g("scs_camera_events_1h", "Events in the last hour, by type.", n, type=typ, **k)
    for status, n in s["clips"].items():
        g("scs_clips", "Clips by status.", n, status=status)
    g(
        "scs_clips_quarantined_total",
        "Clips held back because a face survived the blur (post-blur audit).",
        s["clips"].get("quarantined", 0),
        "counter",
    )
    shelf = s.get("shelf_events") or {}
    for action in ("pickup", "put_back", "touch"):  # every type always present, so 'no events' is visible
        g(
            "scs_shelf_events_total",
            "Classified shelf reaches since the event log began (pruning keeps it).",
            shelf.get(action, 0),
            "counter",
            type=action,
        )
    for u in s.get("shelf_unresolved") or []:
        g(
            "scs_shelf_unresolved_total",
            "Shelf reaches dropped with no event (fail closed), by camera, zone, reason.",
            u["count"],
            "counter",
            camera=u["camera"],
            zone=u["zone"],
            reason=u["reason"],
        )
    g("scs_store_open", "1 inside the store's configured opening hours, else 0.", int(s.get("open", True)))
    q = s.get("quarantine") or {}
    g(
        "scs_quarantine_purged_total",
        "Quarantined clips purged after their short retention.",
        q.get("purged_total"),
        "counter",
    )
    g("scs_quarantine_clips", "Clips currently held in quarantine.", q.get("count"))
    g("scs_quarantine_bytes", "Bytes currently held in quarantine.", q.get("bytes"))
    up = s["upload"]
    if up["backend"] != "off":
        g("scs_upload_age_seconds", "Seconds since the upload role's last pass.", up.get("age_s"))
        g("scs_upload_failed_files", "Files waiting after failed uploads.", up.get("failed"))
    return "\n".join(o.lines) + "\n"
