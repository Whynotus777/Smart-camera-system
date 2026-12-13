"""Warm standby on a simulated clock: the primary dies and later returns, and the standby opens no camera
session while the primary lives, records after a bounded gap, lets go once the primary is back, and never
double-records with a second standby process."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from site_helpers import make_segments

from scs.site import standby as sb
from scs.site.backfill import backfill
from scs.site.cli import main
from scs.site.config import StoreConfig
from scs.site.status import collect

LIMIT = 2  # Reolink: main-stream sessions per camera
STEP = 1.0  # simulated seconds per step; every recorder retries a refused connection each step


class Camera:
    """Refuses a session past LIMIT; a dead box's sessions linger `expiry_s` before the camera frees them."""

    def __init__(self, expiry_s: float) -> None:
        self.expiry_s = expiry_s
        self.sessions: list[tuple[str, float | None]] = []  # (owner, frees_at or None while held)
        self.opened: list[tuple[str, float]] = []
        self.refused: list[tuple[str, float]] = []
        self.peak = 0  # most sessions ever open at once

    def live(self, now: float) -> list[str]:
        return [o for o, t in self.sessions if t is None or t > now]

    def connect(self, owner: str, now: float) -> bool:
        if len(self.live(now)) >= LIMIT:
            self.refused.append((owner, now))
            return False
        self.sessions.append((owner, None))
        self.peak = max(self.peak, len(self.live(now)))
        self.opened.append((owner, now))
        return True

    def drop(self, owner: str, now: float, linger: float = 0.0) -> None:
        self.sessions = [(o, now + linger if o == owner and t is None else t) for o, t in self.sessions]


class World:
    """A primary box (record + live sessions) and a standby recorder on one camera, one second per step."""

    def __init__(self, cfg: StoreConfig, expiry_s: float, die: float, back: float) -> None:
        self.cfg, self.cam, self.die, self.back, self.now = cfg, Camera(expiry_s), die, back, 0.0
        self.rec: dict[str, set[int]] = {"primary": set(), "standby": set()}
        self.standby_on = self.standby_connected = False
        self.primary_sessions: set[str] = set()

    def alive(self) -> bool:
        return not self.die <= self.now < self.back

    def step(self) -> None:
        t, held = self.now, self.primary_sessions
        if not self.alive() and held:  # the box died: its sessions stay on the camera until it times them out
            for o in held:
                self.cam.drop(o, t, self.cam.expiry_s)
            held.clear()
        if self.alive():
            for o in ("primary-rec", "primary-live"):  # (re)booted box connects, retrying while refused
                if o not in held and self.cam.connect(o, t):
                    held.add(o)
            if "primary-rec" in held:
                self.rec["primary"].add(int(t))
        if self.standby_on:
            self.standby_connected = self.standby_connected or self.cam.connect("standby", t)
            if self.standby_connected:
                self.rec["standby"].add(int(t))
        self.now += STEP

    def probe(self, _url: str, _timeout: float) -> dict | None:
        if not self.alive():
            return None
        up = "primary-rec" in self.primary_sessions
        return {"healthy": up, "down": [] if up else ["cam01", "cam02"]}

    def start(self, _cfg: StoreConfig, _say: object) -> object:
        self.standby_on = True

        def release() -> None:
            self.standby_on = self.standby_connected = False
            self.cam.drop("standby", self.now)

        return release


def standby_cfg(cfg: StoreConfig) -> StoreConfig:
    ha = cfg.ha.model_copy(update={"mode": "standby", "peer_url": "http://primary:8780"})
    return cfg.model_copy(update={"ha": ha})


def simulate(cfg: StoreConfig, expiry_s: float, die: float = 100.0, back: float = 300.0, end: float = 400.0):
    cfg = standby_cfg(cfg)
    w = World(cfg, expiry_s, die, back)
    s = sb.Standby(cfg, w.probe, w.start, lambda: w.now, lambda _: None)
    takeover = None
    while w.now < end:
        if w.now % cfg.ha.poll_s == 0:
            s.tick()
            takeover = w.now if takeover is None and s.active else takeover
        w.step()
    return w, s, takeover


@pytest.mark.parametrize("expiry_s", [0.0, 20.0, 45.0])
def test_primary_dies_and_returns_with_no_early_connection_and_a_bounded_gap(cfg: StoreConfig,
                                                                              expiry_s: float):
    w, s, takeover = simulate(cfg, expiry_s)
    ha = w.cfg.ha
    detect = ha.down_polls * ha.poll_s
    assert takeover is not None and takeover <= w.die + detect
    standby_tries = [t for o, t in w.cam.opened + w.cam.refused if o == "standby"]
    assert min(standby_tries) >= takeover  # never touched a camera while the primary was alive or unconfirmed
    assert w.cam.peak <= LIMIT
    refused_while_dead = {o for o, t in w.cam.refused if t < w.back}
    assert refused_while_dead <= {"standby"} and bool(refused_while_dead) == (expiry_s > takeover - w.die)
    # recording gap: the primary's last second to the standby's first, bounded by detection or session expiry
    gap = min(w.rec["standby"]) - (max(r for r in w.rec["primary"] if r < w.die) + 1)
    assert gap <= max(detect, expiry_s) + STEP
    # no gap once the primary is back, and the standby let go after up_polls healthy polls
    covered = w.rec["primary"] | w.rec["standby"]
    assert all(t in covered for t in range(int(min(w.rec["standby"])), int(w.now)))
    overlap = len(w.rec["standby"] & w.rec["primary"])
    assert overlap <= ha.up_polls * ha.poll_s and not s.active and not w.standby_on
    assert "standby" not in w.cam.live(w.now)
    starved = [t for o, t in w.cam.refused if o.startswith("primary")]  # the standby still held a session
    assert all(w.back <= t <= w.back + ha.up_polls * ha.poll_s for t in starved)
    assert "primary-live" in w.cam.live(w.now) and "primary-rec" in w.cam.live(w.now)
    events = [json.loads(x) for x in (w.cfg.store_dir / sb.LEDGER).read_text().splitlines()]
    assert [e["event"] for e in events] == ["takeover", "handback"] and {e["epoch"] for e in events} == {1}
    print(f"camera frees dead sessions after {expiry_s:g} s: recording gap {gap:g} s; "
          f"on return {overlap} s overlap, primary live starved {len(starved)} s")


def test_a_primary_that_is_alive_but_has_one_camera_down_is_left_alone(cfg: StoreConfig):
    def never(*_: object) -> object:
        pytest.fail("the standby opened the cameras")

    s = sb.Standby(standby_cfg(cfg), lambda *_: {"healthy": False, "down": ["cam01"]}, never, lambda: 0.0,
                   lambda _: None)
    for _ in range(10):
        s.tick()
    assert not s.active


def test_only_one_standby_process_may_record_and_a_crash_does_not_resume(cfg: StoreConfig):
    cfg, started = standby_cfg(cfg), []

    def start(_c: object, _s: object) -> object:
        started.append(1)
        return lambda: None

    def silent(*_: object) -> None:
        return None  # the primary never answers

    a = sb.Standby(cfg, silent, start, lambda: 1.0, lambda _: None)
    b = sb.Standby(cfg, silent, start, lambda: 1.0, lambda _: None)
    for _ in range(cfg.ha.down_polls):
        a.tick()
        b.tick()
    assert a.active and not b.active and len(started) == 1  # the lease is exclusive
    assert "takeover_refused" in (cfg.store_dir / sb.LEDGER).read_text()
    del a, b  # the process dies while active: the state file says active, the lock goes with it
    c = sb.Standby(cfg, silent, start, lambda: 2.0, lambda _: None)
    assert not c.active and "restarted_while_active" in (cfg.store_dir / sb.LEDGER).read_text()


def test_status_shows_the_standby_and_alerts_while_it_records(cfg: StoreConfig):
    cfg = standby_cfg(cfg)
    assert collect(cfg)["standby"] is None
    s = sb.Standby(cfg, lambda *_: None, lambda *_: (lambda: None), lambda: 1000.0, lambda _: None)
    for _ in range(cfg.ha.down_polls):
        s.tick()
    st = collect(cfg)
    assert st["standby"]["state"] == "active" and st["standby"]["epoch"] == 1
    assert "standby" in [a["key"] for a in st["alerts"]]
    s.stop()
    assert collect(cfg)["standby"]["state"] == "watching"


def test_config_and_cli_keep_a_standby_off_the_cameras(cfg: StoreConfig, tmp_path: Path):
    plain = cfg.model_dump(mode="json")
    with pytest.raises(ValueError, match="peer_url"):
        StoreConfig.model_validate({**plain, "ha": {"mode": "standby"}})
    path = tmp_path / "standby.yaml"
    path.write_text(yaml.safe_dump({**plain, "ha": {"mode": "standby", "peer_url": "http://p:8780"}}))
    assert main(["run", "record", str(path)]) == 2 and main(["run", "live", str(path)]) == 2


def test_backfill_copies_only_what_the_primary_lacks_and_rejects_broken(cfg: StoreConfig, tmp_path: Path):
    t0 = 1_800_000_000.0
    make_segments(cfg, "cam01", t0, 4)  # the standby's store: four segments
    broken = cfg.store_dir / "segments" / "cam01" / "cam01_20270115T080020Z.ts"
    broken.write_bytes(b"not video")
    primary = cfg.model_copy(update={"data_root": tmp_path / "primary"})
    make_segments(primary, "cam01", t0, 1)  # the primary only has the first
    assert backfill(cfg.store_dir, primary.store_dir) == {"copied": 3, "present": 1, "rejected": 1}
    names = sorted(p.name for p in (primary.store_dir / "segments" / "cam01").iterdir())
    assert len(names) == 4 and not any(n.startswith(".") for n in names)


def test_handback_backfills_the_primary_and_a_failed_copy_is_only_logged(cfg: StoreConfig, tmp_path: Path):
    t0 = 1_800_000_000.0
    make_segments(cfg, "cam01", t0, 3)  # what this standby recorded while the primary was down
    primary = tmp_path / "primary-mount"
    ha = cfg.ha.model_copy(update={"mode": "standby", "peer_url": "http://p:8780", "backfill_to": primary})
    sbcfg = cfg.model_copy(update={"ha": ha})
    s = sb.Standby(sbcfg, lambda *_: None, lambda *_: (lambda: None), lambda: 1.0, lambda _: None)
    for _ in range(sbcfg.ha.down_polls):
        s.tick()
    s.probe = lambda *_: {"healthy": True, "down": []}
    for _ in range(sbcfg.ha.up_polls):
        s.tick()
    assert s.copying is not None
    s.copying.join(60)
    assert len(list((primary / "segments" / "cam01").glob("*.ts"))) == 3
    events = [json.loads(x) for x in (sbcfg.store_dir / sb.LEDGER).read_text().splitlines()]
    assert [e["event"] for e in events] == ["takeover", "handback", "backfill"]
    assert "'copied': 3" in events[-1]["detail"]

    def broken(_src: Path, _dst: Path) -> dict[str, int]:
        raise OSError("mount went away")

    s2 = sb.Standby(sbcfg, lambda *_: None, lambda *_: (lambda: None), lambda: 2.0, lambda _: None, broken)
    s2._backfill(primary)
    assert "backfill_failed" in (sbcfg.store_dir / sb.LEDGER).read_text()

