"""Box NTP offset (chrony) and per-camera clock drift (ONVIF), measured off the request path, so a drifting
clock turns the store unhealthy before it silently misaligns clip cuts with events.

Clip windows come from box time (segment filenames, event timestamps), so the box clock must track NTP:
over `MAX_OFFSET_S` or unsynchronised is unhealthy. Camera clocks are read with ONVIF
GetSystemDateAndTime (unauthenticated by spec) and compared with the box at the request midpoint; their
whole-second resolution is centred by adding 0.5 s. A camera that does not answer reports no drift rather
than a guess.
"""

from __future__ import annotations

import calendar
import re
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from scs.site.config import StoreConfig

MAX_OFFSET_S = 1.0
_ASK_TIME = (b'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>'
             b'<GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/></s:Body></s:Envelope>')
_UTC = re.compile(r"UTCDateTime>(.*?)</[\w:]*UTCDateTime", re.S)
_FIELD = re.compile(r"<[\w:]*(Year|Month|Day|Hour|Minute|Second)>(\d+)<")


def chrony_tracking(run: Callable[..., Any] = subprocess.run) -> tuple[float | None, bool | None]:
    """(box offset from NTP in seconds, synchronised) from `chronyc -c tracking`, (None, None) without it."""
    try:
        out = run(["chronyc", "-c", "tracking"], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    f = out.strip().split(",")
    if len(f) < 14:
        return None, None
    return float(f[4]), f[13] != "Not synchronised"


def parse_utc(xml: str) -> float | None:
    """Epoch seconds of the UTCDateTime in an ONVIF GetSystemDateAndTime reply."""
    m = _UTC.search(xml)
    v = {k: int(n) for k, n in _FIELD.findall(m.group(1))} if m else {}
    if len(v) < 6:
        return None
    return float(calendar.timegm((v["Year"], v["Month"], v["Day"], v["Hour"], v["Minute"], v["Second"])))


def camera_drift(host: str, timeout_s: float = 2.0) -> float | None:
    """Camera clock minus box clock in seconds, or None when the camera does not answer."""
    req = urllib.request.Request(f"http://{host}/onvif/device_service", data=_ASK_TIME,  # noqa: S310 (LAN camera)
                                 headers={"Content-Type": "application/soap+xml; charset=utf-8"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:  # noqa: S310
            cam = parse_utc(r.read().decode(errors="replace"))
    except OSError:
        return None
    return None if cam is None else round(cam + 0.5 - (t0 + time.time()) / 2, 2)


def measure(cfg: StoreConfig, run: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    offset, synced = chrony_tracking(run)
    hosts = {c.camera_id: c.onvif_host for c in cfg.cameras if c.onvif_host}
    with ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        drift = dict(zip(hosts, pool.map(camera_drift, hosts.values()), strict=True))
    return {"ts": time.time(), "ntp_offset_s": offset, "ntp_synced": synced, "camera_drift_s": drift}


def issues(clock: dict[str, Any] | None) -> list[str]:
    """Why the clocks make the store unhealthy; unknown values (no chrony, silent camera) are not issues."""
    if not clock:
        return []
    out = []
    if (off := clock["ntp_offset_s"]) is not None and abs(off) > MAX_OFFSET_S:
        out.append(f"box clock {off:+.3f} s from NTP")
    if clock["ntp_synced"] is False:
        out.append("box clock not synchronised to NTP")
    out += [f"{cam} clock {d:+.1f} s from box" for cam, d in clock["camera_drift_s"].items()
            if d is not None and abs(d) > MAX_OFFSET_S]
    return out


class ClockWatch:
    """Re-measures every `interval_s` on a daemon thread; `latest` is what the status page shows."""

    def __init__(self, cfg: StoreConfig, interval_s: float = 60.0, run: Callable[..., Any] = subprocess.run):
        self.cfg, self.interval_s, self.run = cfg, interval_s, run
        self.latest: dict[str, Any] | None = None

    def start(self, stop: threading.Event) -> ClockWatch:
        def loop() -> None:
            while not stop.is_set():
                self.latest = measure(self.cfg, self.run)
                stop.wait(self.interval_s)

        threading.Thread(target=loop, daemon=True).start()
        return self
