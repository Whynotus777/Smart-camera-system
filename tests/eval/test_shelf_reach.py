"""Checks the shelf-reach eval tool: label episodes, scoring, config loading, cached rows and a replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from eval import shelf_reach as sr
from scs.contracts import FrameRef, Pose, Track

W, H, FPS = 320, 240, 30.0


def config(tmp: Path, **extra: object) -> sr.Config:
    (tmp / "labels").mkdir(exist_ok=True)
    (tmp / "labels" / "a.json").write_text(json.dumps({"intervals": [[1.0, 2.0], [2.5, 3.0], [9.0, 10.0]]}))
    body = {
        "videos": "v",
        "labels": "labels",
        "cache": "c",
        "names": ["a"],
        "zone": {"y": [0.0, 0.4], "bays": 4},
    }
    (tmp / "cfg.yaml").write_text(json.dumps(body | extra))
    return sr.Config.load(tmp / "cfg.yaml")


def test_episodes_merge_close_intervals_and_cut_at_until() -> None:
    iv = [(9.0, 10.0), (1.0, 2.0), (2.5, 3.0)]
    assert sr.episodes(iv, 1.0) == [(1.0, 3.0), (9.0, 10.0)]
    assert sr.episodes(iv, 1.0, until=5.0) == [(1.0, 3.0)]
    assert sr.episodes(iv, 0.1) == [(1.0, 2.0), (2.5, 3.0), (9.0, 10.0)]


def test_score_counts_episodes_found_and_events_on_episodes() -> None:
    eps = [(1.0, 3.0), (9.0, 10.0)]
    spans = [(1.2, 1.5), (3.4, 3.6), (5.0, 5.2)]
    got = sr.score(spans, eps, slack=0.5)
    assert got == {"episodes": 2, "found": 1, "events": 3, "on_episode": 2}


def test_config_resolves_paths_zone_and_labels(tmp_path: Path) -> None:
    cfg = config(tmp_path, video_pattern="{name}_crop.mp4")
    assert cfg.videos == tmp_path / "v" and cfg.video_pattern == "{name}_crop.mp4"
    assert cfg.y == (0.0, 0.4) and cfg.bays == 4
    zs = sr.zones(cfg)
    assert [z.id for z in zs] == ["bay0", "bay1", "bay2", "bay3"]
    assert all({y for _, y in z.polygon} == {0.0, 0.4} for z in zs)
    assert sr.read_labels(cfg, "a") == [(1.0, 2.0), (2.5, 3.0), (9.0, 10.0)]


class FakePoses:
    """An estimator that returns one fixed COCO17 skeleton per track."""

    def estimate(self, frame: FrameRef, image: object, tracks: list[Track]) -> list[Pose]:
        kp = [(float(i), 1.0, 0.9) for i in range(17)]
        return [Pose(frame=frame, track_id=t.track_id, model_id="fake", keypoints=kp) for t in tracks]


def test_build_rows_keeps_only_body_keypoints_and_stable_ids() -> None:
    frames = [(k, np.zeros((H, W, 3), np.uint8)) for k in (0, 6, 12)]
    rows = sr.build_rows(frames, lambda _img: [(10.0, 10.0, 60.0, 120.0)], FakePoses(), FPS)
    assert [r["ids"] for r in rows] == [[1], [1], [1]]
    assert (rows[0]["w"], rows[0]["h"]) == (W, H)
    stored = rows[0]["kps"]["1"]
    assert len(stored) == 12 and stored[0][0] == 5.0 and stored[-1][0] == 16.0


def test_replay_off_and_on_run_on_cached_rows() -> None:
    cfg = sr.Config(Path("."), Path("."), Path("."), ["a"], y=(0.0, 0.4), bays=1)
    rows, frames = [], []
    for k in range(60):
        img = np.full((H, W, 3), 90, np.uint8)
        if 20 <= k < 40:
            img[10:50, 140:200] = 255 * (k % 2)  # a flickering block: steady in-zone motion
        frames.append(img)
        rows.append({"k": k, "w": W, "h": H, "ids": [1], "boxes": [[120.0, 40.0, 200.0, 230.0]], "kps": {}})
    zs = sr.zones(cfg)
    got = sr.replay(rows, lambda k: frames[k], zs, FPS)
    off, on = got["off"], got["on"]
    assert off, "the box+motion path must see a block entering the zone"
    assert sr.score(off, [(0.6, 1.4)], 0.5)["found"] == 1
    assert on == off, "with no pose wrists the ON path falls back to the OFF behaviour"


def scene(
    wrist: tuple[float, float],
    elbow: tuple[float, float] = (170.0, 45.0),
    shoulder: tuple[float, float] = (150.0, 70.0),
) -> tuple[list[dict[str, object]], list[np.ndarray]]:
    """60 frames with a flickering block in the shelf zone and a person whose right arm ends at wrist (px)."""
    off = (0.0, 0.0, 0.0)
    body = [off] * 12  # COCO17 5..16: shoulders, elbows, wrists, hips, knees, ankles
    body[1], body[3], body[5] = (*shoulder, 0.9), (*elbow, 0.9), (*wrist, 0.9)
    frames, rows = [], []
    for k in range(60):
        img = np.full((H, W, 3), 90, np.uint8)
        if 20 <= k < 40:
            img[10:50, 140:200] = 255 * (k % 2)
        frames.append(img)
        rows.append(
            {"k": k, "w": W, "h": H, "ids": [1], "boxes": [[120.0, 40.0, 200.0, 230.0]], "kps": {"1": body}}
        )
    return rows, frames


@pytest.mark.parametrize(("wrist", "events"), [((190.0, 20.0), True), ((190.0, 200.0), False)])
def test_on_path_takes_the_hand_from_the_pose_wrist(wrist: tuple[float, float], events: bool) -> None:
    cfg = sr.Config(Path("."), Path("."), Path("."), ["a"], y=(0.0, 0.4), bays=1)
    rows, frames = scene(wrist)
    zs = sr.zones(cfg)
    got = sr.replay(rows, lambda k: frames[k], zs, FPS)
    assert got["off"], "OFF sees the motion either way"
    assert bool(got["on"]) is events, "ON reaches only when the wrist is in the zone"
    assert bool(got["hybrid"]) is events, "the hybrid follows a confident wrist"


def test_hybrid_falls_back_to_the_motion_proxy_when_the_wrist_is_unsure() -> None:
    cfg = sr.Config(Path("."), Path("."), Path("."), ["a"], y=(0.0, 0.4), bays=1)
    rows, frames = scene((190.0, 20.0))
    for row in rows:
        row["kps"]["1"][5] = (190.0, 20.0, 0.0)  # the wrist is seen with no confidence
    got = sr.replay(rows, lambda k: frames[k], sr.zones(cfg), FPS)
    assert got["hybrid"] == got["off"] and got["off"]


def test_unquoted_clip_ids_stay_text(tmp_path: Path) -> None:
    text = "videos: v\nlabels: l\ncache: c\nnames: [27_1, 28_1]\nstill_frames: 3\n"
    text += "zone: {y: [0.3, 0.5], bays: 8}\n"
    (tmp_path / "cfg.yaml").write_text(text)
    cfg = sr.Config.load(tmp_path / "cfg.yaml")
    assert cfg.names == ["27_1", "28_1"] and cfg.bays == 8 and cfg.y == (0.3, 0.5)
    assert cfg.still_frames == 3


def test_mat_labels_without_scipy_fail_with_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "scipy.io", None)
    cfg = sr.Config(tmp_path, tmp_path, tmp_path, ["a"])
    with pytest.raises(ImportError, match=r"scipy.*\.\[merl\]"):
        sr.read_labels(cfg, "a")


def test_hand_beyond_moves_confident_wrists_along_the_forearm() -> None:
    body = [(0.0, 0.0, 0.0)] * 12
    body[3], body[5] = (100.0, 100.0, 0.9), (110.0, 80.0, 0.9)  # right elbow, right wrist
    body[2], body[4] = (50.0, 50.0, 0.9), (60.0, 60.0, 0.1)  # left wrist unsure
    assert sr.hand_beyond(body, 0.5, 0.3)[5] == (115.0, 70.0, 0.9)
    assert sr.hand_beyond(body, 0.5, 0.3)[4] == (60.0, 60.0, 0.1)
    assert sr.hand_beyond(body, 0.0, 0.3) == [tuple(p) for p in body]


def test_hand_point_brings_a_wrist_just_below_the_zone_into_it() -> None:
    cfg = sr.Config(Path("."), Path("."), Path("."), ["a"], y=(0.0, 0.4), bays=1)
    rows, frames = scene((180.0, 105.0), elbow=(165.0, 150.0), shoulder=(150.0, 200.0))
    run = lambda extend: sr.replay(rows, lambda k: frames[k], sr.zones(cfg), FPS, extend=extend)  # noqa: E731
    assert not run(0.0)["on"], "the wrist alone stops short of the zone"
    assert run(0.5)["on"], "the hand beyond it is inside"
