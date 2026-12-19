"""Shelf interactions and zone dwell: one event per reach, hysteresis against jitter, deterministic ids."""

from __future__ import annotations

from site_helpers import H, W, ref

from scs.contracts import EventType, Pose, Track
from scs.site.config import StoreConfig
from scs.site.interaction import ShelfInteractionDetector, ZoneDwell, hand_points

IN, OUT = (0.30 * W, 0.5 * H), (0.70 * W, 0.5 * H)  # wrist positions inside / outside shelf s1


def pose(ts: float, wrist: tuple[float, float], conf: float = 0.9, tid: int = 1) -> Pose:
    kps = [(0.6 * W, 0.4 * H, 0.9)] * 17
    kps[8] = (wrist[0] + 400, wrist[1], 0.9)  # right elbow, forearm pointing left
    kps[10] = (wrist[0], wrist[1], conf)  # right wrist
    return Pose(frame=ref(ts), track_id=tid, keypoints=kps, model_id="fake")


def run(det: ShelfInteractionDetector, wrists: list) -> list:
    out = []
    for i, w in enumerate(wrists):
        out += det.update(ref(i * 0.1), [pose(i * 0.1, w)] if w else [])
    return out


def detector(cfg: StoreConfig) -> ShelfInteractionDetector:
    return ShelfInteractionDetector("cam01", list(cfg.cameras[0].zones), cfg.interaction)


def test_one_reach_is_one_event_with_clip_window(cfg: StoreConfig):
    ev = run(detector(cfg), [OUT] * 3 + [IN] * 5 + [OUT] * 4)
    assert len(ev) == 1
    e = ev[0]
    assert (e.type, e.zone_id, e.track_id) == (EventType.SHELF_INTERACTION, "s1", 1)
    assert e.data["kind"] == "pickup_candidate"
    assert abs(e.ts - 0.3) < 1e-9 and abs(e.data["t_end"] - 0.7) < 1e-9
    assert e.data["clip_window"] == [0.3 - 4, 0.7 + 4] and e.data["hands"] == ["right"]
    assert (e.data["aisle"], e.data["planogram"]) == ("1", "A1-L")


def test_single_frame_jitter_is_ignored_and_short_gaps_bridged(cfg: StoreConfig):
    assert run(detector(cfg), [OUT, IN, OUT, OUT, OUT, OUT]) == []  # needs 2 frames in to open
    ev = run(detector(cfg), [IN, IN, OUT, OUT, IN, IN, OUT, OUT, OUT])  # gap < exit_frames: same reach
    assert len(ev) == 1 and ev[0].data["frames_in"] == 4


def test_low_confidence_and_missing_poses(cfg: StoreConfig):
    det = detector(cfg)
    assert [e for i in range(6) for e in det.update(ref(i * 0.1), [pose(i * 0.1, IN, conf=0.1)])] == []
    ev = run(detector(cfg), [IN, IN, IN, None, None, None])  # track vanishes: closes after exit_frames
    assert len(ev) == 1


def test_hand_extension_reaches_past_the_wrist(cfg: StoreConfig):
    p = pose(0, (0.41 * W, 0.5 * H))  # wrist just outside; elbow to its right, so the hand is further left
    (x, _), _ = hand_points(p, cfg.interaction.hand_extend, 0.3)["right"]
    assert x < 0.40 * W


def test_max_duration_truncates_and_flush_closes(cfg: StoreConfig):
    det = detector(cfg)
    ev = run(det, [IN] * 302)  # 30 s at 10 fps
    assert len(ev) == 1 and ev[0].data["truncated"]
    det2 = detector(cfg)
    run(det2, [IN] * 4)
    flushed = det2.flush()
    assert len(flushed) == 1 and not det2.visits


def test_event_ids_are_deterministic(cfg: StoreConfig):
    seq = [IN] * 4 + [OUT] * 3
    assert run(detector(cfg), seq)[0].event_id == run(detector(cfg), seq)[0].event_id


def test_zone_dwell_enter_exit_and_lost(cfg: StoreConfig):
    dw = ZoneDwell("cam01", list(cfg.cameras[0].zones), lost_s=1.0)

    def track(ts: float, x: float) -> Track:
        return Track(frame=ref(ts), track_id=7, bbox=(x - 100, 300, x + 100, 1000), score=0.9)

    ev = dw.update(0.0, [track(0.0, 0.8 * W)]) + dw.update(1.0, [track(1.0, 0.8 * W)])
    assert [e.type for e in ev] == [EventType.ZONE_ENTER] and ev[0].zone_id == "floor"
    ev = dw.update(3.0, [])
    assert [e.type for e in ev] == [EventType.ZONE_EXIT] and ev[0].data["dwell_s"] == 1.0
