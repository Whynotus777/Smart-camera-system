"""The `standby` role: a warm spare box that polls the primary's /healthz and records for every camera
only once the primary is confirmed down, then lets go when it is healthy again, so a dead box costs about a
detection window of footage and a third camera connection is never opened while the primary lives.

Reolink cameras allow two main-stream sessions and the primary already holds both (record + live), so the
standby cannot record in parallel: it connects after N consecutive failed polls, and `recorder.supervise`
keeps retrying with backoff while the camera still holds the dead box's sessions. "Down" means unreachable,
or answering with every camera down; a primary with only some cameras down is alive and left alone. The
standby stops its recorders after M consecutive healthy polls, which already imply the primary is recording.
A takeover holds an exclusive lock on `state/standby.lease` and bumps an epoch (the fencing token written to
every ledger line), so a second standby process on this box can never record too and a crashed one never
resumes on its own: after a restart it watches again. Segments are clock-aligned and named by UTC start, so
the two boxes' footage merges by filename (backfill.py, run on handback when
`ha.backfill_to` is set). Takeovers and handbacks go to
`state/failover.jsonl`, `state/standby.json` and a `standby` alert in /api/status.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from scs.site.backfill import backfill
from scs.site.config import StoreConfig

LEDGER = "state/failover.jsonl"  # one line per takeover, handback or refused takeover
STATE = "state/standby.json"
LEASE = "state/standby.lease"
Probe = Callable[[str, float], dict | None]  # (peer url, timeout) -> /healthz body, or None if unreachable
Start = Callable[[StoreConfig, Callable[[str], None]], Callable[[], None]]  # begin recording; returns release


def probe_health(url: str, timeout_s: float) -> dict | None:
    """The primary's /healthz body (503 carries the same JSON when a camera is down); None if no answer."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=timeout_s) as r:  # noqa: S310
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return json.load(e)
        except ValueError:
            return None
    except (OSError, ValueError):
        return None


def record_in_thread(cfg: StoreConfig, say: Callable[[str], None]) -> Callable[[], None]:
    """Run the `record` role on a thread; the returned release stops every ffmpeg and waits for them."""
    from scs.site import recorder

    stop = threading.Event()
    t = threading.Thread(target=recorder.run, args=(cfg, stop, say), name="standby-record", daemon=True)
    t.start()

    def release() -> None:
        stop.set()
        t.join(30)

    return release


class Standby:
    def __init__(self, cfg: StoreConfig, probe: Probe = probe_health, start: Start = record_in_thread,
                 clock: Callable[[], float] = time.time, say: Callable[[str], None] = print,
                 copy: Callable[[Path, Path], dict[str, int]] = backfill) -> None:
        if cfg.ha.mode != "standby" or not cfg.ha.peer_url:
            raise ValueError("ha.mode must be standby with a peer_url")
        self.cfg, self.probe, self.start, self.clock, self.say = cfg, probe, start, clock, say
        self.copy = copy
        self.copying: threading.Thread | None = None
        self.root = cfg.store_dir
        self.cams = {c.camera_id for c in cfg.cameras if c.record}
        self.fails = self.oks = 0
        self.locked_out = False  # another standby process holds the lease and owns the state file
        self.release: Callable[[], None] | None = None
        self.lease: IO[str] | None = None
        saved = self._saved()
        self.epoch, self.since = int(saved.get("epoch", 0)), saved.get("since")
        if saved.get("state") == "active":  # the last process died while recording: do not resume blind
            self._note("restarted_while_active", "watching again; takeover needs a fresh confirmed outage")
        self._save()

    @property
    def active(self) -> bool:
        return self.release is not None

    def tick(self) -> None:
        """One poll of the primary and, when the run of verdicts is long enough, one takeover or handback."""
        body = self.probe(self.cfg.ha.peer_url or "", self.cfg.ha.probe_timeout_s)
        down = body is None or self.cams <= set(body.get("down", []))
        healthy = body is not None and bool(body.get("healthy"))
        self.fails = self.fails + 1 if down else 0
        self.oks = self.oks + 1 if healthy else 0
        if not self.active and self.fails >= self.cfg.ha.down_polls:
            self._take_over()
        elif self.active and self.oks >= self.cfg.ha.up_polls:
            self._hand_back()
        self._save()

    def _take_over(self) -> None:
        (self.root / "state").mkdir(parents=True, exist_ok=True)
        lease = open(self.root / LEASE, "a+")  # noqa: SIM115 - held open for as long as the takeover lasts
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lease.close()
            if not self.locked_out:
                self._note("takeover_refused", "another standby process on this box holds the lease")
            self.locked_out = True
            return
        self.locked_out = False
        self.epoch += 1
        try:
            self.release = self.start(self.cfg, self.say)
        except Exception as ex:  # noqa: BLE001 - the next poll retries; the lease must not stay held
            self.epoch -= 1
            fcntl.flock(lease, fcntl.LOCK_UN)
            lease.close()
            self._note("takeover_failed", f"{type(ex).__name__}: {ex}")
            return
        self.lease = lease
        lease.truncate(0)
        lease.write(json.dumps({"epoch": self.epoch, "since": self.clock()}))
        lease.flush()
        self._note("takeover", f"primary {self.cfg.ha.peer_url} failed {self.fails} polls running; recording")

    def _hand_back(self) -> None:
        assert self.release and self.lease
        self.release()  # every ffmpeg is gone before the lease is dropped and the ledger says so
        self.release = None
        fcntl.flock(self.lease, fcntl.LOCK_UN)
        self.lease.close()
        self.lease = None
        self._note("handback", f"primary healthy {self.oks} polls in a row; connections released")
        if self.cfg.ha.backfill_to:
            dst = self.cfg.ha.backfill_to
            self.copying = threading.Thread(target=self._backfill, args=(dst,), daemon=True)
            self.copying.start()

    def _backfill(self, dst: Path) -> None:
        """Copy what only this box recorded into the primary's store; the ledger says how it went."""
        try:
            self._note("backfill", f"copied to {dst}: {self.copy(self.root, dst)}")
        except Exception as ex:  # noqa: BLE001 - a failed copy is reported, never fatal; rerun backfill.py by hand
            self._note("backfill_failed", f"{type(ex).__name__}: {ex}")

    def stop(self) -> None:
        if self.active:
            assert self.release and self.lease
            self.release()
            self.release = None
            self.lease.close()
            self.lease = None
            self._note("stopped", "standby role stopped while recording")
            self._save()

    def _saved(self) -> dict[str, Any]:
        try:
            return json.loads((self.root / STATE).read_text())
        except (OSError, ValueError):
            return {}

    def _note(self, event: str, detail: str) -> None:
        line = {"ts": self.clock(), "event": event, "epoch": self.epoch, "detail": detail}
        (self.root / LEDGER).parent.mkdir(parents=True, exist_ok=True)
        with (self.root / LEDGER).open("a") as f:
            f.write(json.dumps(line) + "\n")
        self.say(f"[standby] {event} (epoch {self.epoch}): {detail}")
        if event in ("takeover", "handback"):
            self.since = line["ts"]

    def _save(self) -> None:
        if self.locked_out:
            return
        state = {"mode": "standby", "state": "active" if self.active else "watching", "epoch": self.epoch,
                 "since": self.since, "peer": self.cfg.ha.peer_url, "fails": self.fails, "oks": self.oks,
                 "ts": self.clock()}
        tmp = (self.root / STATE).with_suffix(f".{os.getpid()}.tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.root / STATE)


def read_state(store_dir: Path) -> dict | None:
    """What the standby role last wrote (state/standby.json), or None on a box that never ran it."""
    try:
        return json.loads((store_dir / STATE).read_text())
    except (OSError, ValueError):
        return None


def run(cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print) -> None:
    """The `standby` role: poll the primary every `ha.poll_s` until `stop`, releasing the cameras on exit."""
    sb = Standby(cfg, say=say)
    say(f"[standby] watching {cfg.ha.peer_url} every {cfg.ha.poll_s:g} s, takes over after "
        f"{cfg.ha.down_polls} failed polls")
    try:
        while not stop.is_set():
            sb.tick()
            stop.wait(cfg.ha.poll_s)
    finally:
        sb.stop()
