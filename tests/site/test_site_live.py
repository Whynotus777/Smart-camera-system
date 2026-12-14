"""Live service wiring on CPU: fake detector + fake pose backend through the real tracker, gate, smoother
and events."""

from __future__ import annotations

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
