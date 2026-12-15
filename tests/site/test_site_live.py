"""Live service wiring on CPU: fake detector + fake pose backend through the real tracker, gate, smoother
and events."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
from site_helpers import H, W, ref

from scs.contracts import Detection, EventType, FrameRef, Pose, Track
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.live import LiveService, load_object, tracker_factory

BOX = (0.25 * W, 0.2 * H, 0.45 * W, 0.95 * H)  # a shopper standing at shelf s1


class FakeDetector:
    model_id = "fake-det"

    def __init__(self, present: tuple[float, float] = (0.0, 1e9)) -> None:
        self.present = present  # the shopper is seen only inside this time window

    def detect(self, batch: list) -> list[list[Detection]]:
        lo, hi = self.present
        return [[Detection(frame=r, bbox=BOX, score=0.95)] if lo <= r.ts < hi else [] for r, _ in batch]


class FakeEstimator:
    """Wrist inside the shelf polygon while 1.0 <= ts < 2.0, outside otherwise. Records what it was asked."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def estimate_many(self, jobs: list[tuple[FrameRef, object, list[Track]]]) -> list[list[Pose]]:
        self.calls.append(len(jobs))
        out = []
        for r, _, tracks in jobs:
            x = 0.30 * W if 1.0 <= r.ts < 2.0 else 0.60 * W
            kps = [(0.6 * W, 0.4 * H, 0.9)] * 17  # body (incl. left arm) away from the shelf
            kps[8], kps[10] = (x + 40, 0.5 * H, 0.9), (x, 0.5 * H, 0.9)
            out.append([Pose(frame=r, track_id=t.track_id, keypoints=kps, model_id="fake") for t in tracks])
        return out


def service(cfg: StoreConfig, tmp_log: EventLog) -> tuple[LiveService, FakeEstimator]:
    est = FakeEstimator()
    return LiveService(cfg, FakeDetector(), tracker_factory(cfg), est, tmp_log), est  # type: ignore[arg-type]


def feed(svc: LiveService, t0: float, t1: float, fps: float = 15.0, epoch: int = 0) -> int:
    img = np.zeros((4, 4, 3), np.uint8)
    n = 0
    for i in range(int((t1 - t0) * fps)):
        r = ref(t0 + i / fps, seq=i, epoch=epoch)
        if svc.due(r):
            svc.step([(r, img)])
            n += 1
    return n


def test_pickup_candidate_becomes_event_with_clip_job(cfg: StoreConfig, tmp_path):
    log = EventLog(tmp_path / "e.sqlite")
    svc, est = service(cfg, log)
    svc.detector = FakeDetector((0.9, 2.1))  # a zone needs clear views from before and after the reach
    analysed = feed(svc, 0.0, 4.0)
    assert abs(analysed - 40) <= 1  # 15 fps camera throttled to detect_fps = 10 for 4 s
    svc.flush()  # the before/after classification runs on a worker thread: collect what is still in flight
    rows = log.db.execute("SELECT type, zone_id FROM events WHERE type='shelf_interaction'").fetchall()
    assert rows == [("shelf_interaction", "s1")]
    (job,) = log.due_clips(1e9)
    e = log.event(job.event_id)
    assert e.type == EventType.SHELF_INTERACTION and job.t0 < e.ts < job.t1
    assert all(n == 1 for n in est.calls)  # one batched call per step (one camera per step here)
    snap = svc.snapshot()
    assert snap["cameras"]["cam01"]["analysed"] == analysed and snap["detector"] == "fake-det"
    stored = log.people_between("cam01", 0.0, 4.0)  # one row per analysed frame, for the clip blur to reuse
    assert len(stored) == analysed and [list(BOX)] in [row[3] for row in stored]


def test_reconnect_flushes_open_reach_and_restarts_tracks(cfg: StoreConfig, tmp_path):
    log = EventLog(tmp_path / "e.sqlite")
    svc, _ = service(cfg, log)
    feed(svc, 0.0, 1.5)  # hand in shelf when the camera drops
    tracker = svc.cams["cam01"].tracker
    feed(svc, 1.6, 1.8, epoch=1)
    assert svc.cams["cam01"].tracker is not tracker and svc.cams["cam01"].epoch == 1
    assert log.db.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 1


def test_cameras_without_pose_skip_pose_and_unknown_cameras_are_ignored(cfg: StoreConfig, tmp_path):
    svc, est = service(cfg, EventLog(tmp_path / "e.sqlite"))
    r = ref(0.0, camera_id="cam02")
    assert svc.due(r) and svc.cams["cam02"].smoother is None
    svc.step([(r, np.zeros((4, 4, 3), np.uint8))])
    assert est.calls == [] and not svc.due(ref(0.0, camera_id="nope"))


def test_load_object_resolves_config_strings():
    assert load_object("scs.site.live:LiveService") is LiveService


class RaisingEstimator:
    def estimate_many(self, jobs: list) -> list:
        raise RuntimeError("pose backend down")


def wrist_service(cfg: StoreConfig, tmp_log: EventLog, estimator) -> LiveService:  # noqa: ANN001
    on = cfg.model_copy(update={"interaction": cfg.interaction.model_copy(update={"pose_wrists": True})})
    return LiveService(on, FakeDetector(), tracker_factory(on), estimator, tmp_log)  # type: ignore[arg-type]


def test_pose_wrists_flag_moves_a_pose_camera_to_box_and_motion_with_the_wrist_as_hand(cfg, tmp_path):
    svc = wrist_service(cfg, EventLog(tmp_path / "e.sqlite"), est := FakeEstimator())
    st = svc.cams["cam01"]
    assert st.wrists and st.smoother is None and st.shelf is None and st.motion is not None
    feed(svc, 1.0, 1.6)
    assert est.calls and any(abs(x - 0.30) < 1e-6 for x, _ in st.motion.hand.values())


def test_the_wrist_flag_is_off_by_default_and_changes_nothing(cfg, tmp_path):
    svc, _ = service(cfg, EventLog(tmp_path / "e.sqlite"))
    assert not svc.cams["cam01"].wrists and svc.cams["cam01"].shelf is not None


def test_a_failing_pose_model_fails_closed_to_the_hand_detector(cfg, tmp_path):
    svc = wrist_service(cfg, EventLog(tmp_path / "e.sqlite"), RaisingEstimator())
    feed(svc, 0.0, 1.0)
    st = svc.cams["cam01"]
    assert st.counts["analysed"] > 0 and st.counts["poses"] == 0 and not st.motion.hand


def test_the_wrist_path_adds_little_per_frame_over_the_pose_model_itself(cfg, tmp_path, capsys):
    """CPU cost of gating, batching and turning poses into wrists, with a stub model that costs nothing."""
    import time

    svc = wrist_service(cfg, EventLog(tmp_path / "e.sqlite"), FakeEstimator())
    img = np.zeros((4, 4, 3), np.uint8)
    items = [(svc.cams["cam01"], ref(1.2 + i / 15, seq=i), img, []) for i in range(300)]
    t0 = time.perf_counter()
    for item in items:
        svc._wrists([item])
    ms = 1000 * (time.perf_counter() - t0) / len(items)
    with capsys.disabled():
        print(f"wrist path overhead: {ms:.3f} ms per frame (stub pose model)")
    assert ms < 5


def shadow_service(cfg, tmp_path, estimator):  # noqa: ANN001, ANN201
    on = cfg.model_copy(update={"interaction": cfg.interaction.model_copy(update={"shadow_wrists": True})})
    return LiveService(on, FakeDetector(), tracker_factory(on), estimator, EventLog(tmp_path / "s.sqlite"))  # type: ignore[arg-type]


def emitted(svc: LiveService, t0: float, t1: float) -> list[str]:
    img = np.zeros((4, 4, 3), np.uint8)
    out: list[str] = []
    for i in range(int((t1 - t0) * 15)):
        r = ref(t0 + i / 15, seq=i)
        if svc.due(r):
            out += [e.event_id for e in svc.step([(r, img)])]
    return out


def test_shadow_is_off_by_default_and_runs_the_pose_model_only_when_asked(cfg, tmp_path):
    plain, est = service(cfg, EventLog(tmp_path / "e.sqlite"))
    assert plain.cams["cam01"].shadow is None
    emitted(plain, 0.0, 2.5)
    shadowed = shadow_service(cfg, tmp_path, est2 := FakeEstimator())
    assert shadowed.cams["cam01"].shadow is not None
    emitted(shadowed, 0.0, 2.5)
    assert est2.calls


def stored(svc: LiveService) -> list[tuple]:
    svc.detector = FakeDetector((0.9, 2.1))
    feed(svc, 0.0, 4.0)
    svc.flush()
    return svc.log.db.execute("SELECT type, zone_id, ts FROM events ORDER BY ts, type").fetchall()


def test_shadow_never_changes_what_production_emits(cfg, tmp_path):
    base, _ = service(cfg, EventLog(tmp_path / "e.sqlite"))
    want = stored(base)
    assert want
    assert stored(shadow_service(cfg, tmp_path, FakeEstimator())) == want


def test_a_failing_shadow_switches_itself_off_and_production_carries_on(cfg, tmp_path, caplog, monkeypatch):
    base, _ = service(cfg, EventLog(tmp_path / "e.sqlite"))
    svc = shadow_service(cfg, tmp_path, FakeEstimator())

    def boom(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("shadow bug")

    monkeypatch.setattr(svc.cams["cam01"].shadow, "update", boom)
    with caplog.at_level(logging.WARNING):
        assert stored(svc) == stored(base)
    assert svc.cams["cam01"].shadow is None and "switched off" in caplog.text


def test_a_failing_pose_model_leaves_the_shadow_running_as_the_motion_path(cfg, tmp_path):
    svc = shadow_service(cfg, tmp_path, RaisingEstimator())
    st = svc.cams["cam01"]
    assert svc._wrists([(st, ref(1.0), np.zeros((4, 4, 3), np.uint8), [])]) == [None]
    assert st.shadow is not None


def shadow_lines(caplog):  # noqa: ANN001, ANN201
    return [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("shadow ")
    ]


def test_shadow_lines_carry_only_anonymous_ids_times_and_the_typed_action(cfg, tmp_path, caplog):
    ev = SimpleNamespace(camera_id="cam01", zone_id="s1", track_id=7, ts=1.5, data={"t_end": 2.0})
    typed = SimpleNamespace(camera_id="cam01", zone_id="s1", track_id=7, ts=2.5, data={"action": "pickup"})
    st = shadow_service(cfg, tmp_path, FakeEstimator()).cams["cam01"]
    st.shadow = SimpleNamespace(update=lambda *_a: [ev], busy=set())
    st.shadow_change = SimpleNamespace(update=lambda *_a, **_k: [typed])
    with caplog.at_level(logging.INFO):
        LiveService._shadow(st, ref(1.5), None, [], None, [ev], [typed])
    lines = shadow_lines(caplog)
    assert {(x["stream"], x["kind"]) for x in lines} == {
        (s, k) for s in ("production", "pose_wrist") for k in ("reach", "typed")
    }
    keys = {"stream", "kind", "camera", "zone", "track", "ts", "t_end"}
    assert all(set(x) == keys | ({"action"} if x["kind"] == "typed" else set()) for x in lines)
    assert {x["action"] for x in lines if x["kind"] == "typed"} == {"pickup"}


def test_a_failing_shadow_classifier_switches_the_shadow_off_and_production_carries_on(
    cfg, tmp_path, caplog, monkeypatch
):
    base, _ = service(cfg, EventLog(tmp_path / "e.sqlite"))
    svc = shadow_service(cfg, tmp_path, FakeEstimator())

    def boom(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("classifier bug")

    monkeypatch.setattr(svc.cams["cam01"].shadow_change, "update", boom)
    with caplog.at_level(logging.WARNING):
        assert stored(svc) == stored(base)
    cam = svc.cams["cam01"]
    assert cam.shadow is None and cam.shadow_change is None and "switched off" in caplog.text


def test_the_shadow_classifies_in_line_and_never_borrows_the_production_pool(cfg, tmp_path):
    st = shadow_service(cfg, tmp_path, FakeEstimator()).cams["cam01"]
    assert st.shadow_change is not None and st.shadow_change.pool is None and st.change.pool is not None


def test_closing_a_camera_logs_the_shadow_reaches_still_open(cfg, tmp_path, caplog):
    ev = SimpleNamespace(camera_id="cam01", zone_id="s1", track_id=7, ts=1.5, data={"t_end": 2.0})
    st = shadow_service(cfg, tmp_path, FakeEstimator()).cams["cam01"]
    st.shadow = SimpleNamespace(flush=lambda: [ev])
    st.shadow_change = SimpleNamespace(flush=lambda *_a: [ev])
    with caplog.at_level(logging.INFO):
        LiveService._closing(st)
    assert {x["kind"] for x in shadow_lines(caplog) if x["stream"] == "pose_wrist"} == {"reach", "typed"}
    assert st.shadow is not None
