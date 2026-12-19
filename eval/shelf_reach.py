"""Scores the shelf-reach pipeline on any labelled overhead video set with the hand taken from the motion
proxy (off), the pose wrist (on) or the wrist with the proxy as fallback (hybrid): reach events against
merged label episodes. Videos, labels and zone come from a YAML config (python -m eval.shelf_reach CFG);
boxes and body keypoints are cached per video, never face points, and data and caches stay out of git."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scs.contracts import Event, FrameRef, Pose, Track
from scs.site.config import Interaction, StoreZone
from scs.site.shelf import MotionInteractionDetector, ShelfChange, person_boxes
from scs.site.wrists import wrists_from_poses

MIN_BOX_AREA = 1600  # px^2: a person box smaller than 40x40 is a stray detection
BODY = range(5, 17)  # COCO17 shoulders to ankles; the five face points are dropped before anything is cached


class _Loader(yaml.SafeLoader):
    """YAML 1.1 reads bare 27_1 as 271; only plain digits are ints here, so clip ids stay text."""


_Loader.yaml_implicit_resolvers = {
    k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:int"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:int", re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$"), list("-+0123456789")
)


@dataclass(frozen=True)
class Config:
    videos: Path  # a directory of videos, one per name (video_pattern)
    labels: Path  # a directory of <name>.json ({"intervals": [[start_s, end_s], ...]}) or <name>_label.mat
    names: list[str]
    cache: Path
    video_pattern: str = "{name}.mp4"
    x: tuple[float, float] = (
        0.0,
        1.0,
    )  # the shelf front as bays across x, between y[0] and y[1] (frame fractions)
    y: tuple[float, float] = (0.0, 0.5)
    bays: int = 8
    step: int = 6  # decode every step-th frame
    max_s: float = 75.0
    slack_s: float = 0.5  # an event matches an episode this close
    merge_gap_s: float = 1.0  # label intervals closer than this are one reach episode
    still_frames: int = (
        0  # a confident wrist this many (10 fps) frames in the zone opens a reach without motion
    )
    hand_extend: float = 0.0  # the hand sits this fraction of the elbow-to-wrist vector beyond the wrist
    mat_classes: tuple[int, ...] = (
        0,
        1,
        2,
    )  # MERL tlabs classes that are an arm out: reach, retract, hand in

    @classmethod
    def load(cls, path: Path) -> Config:
        raw: dict[str, Any] = yaml.load(path.read_text(), _Loader)  # noqa: S506 (the loader is a SafeLoader)
        kw = {**raw, **raw.pop("zone", {})}
        kw.pop("zone", None)
        for key in ("videos", "labels", "cache"):
            kw[key] = path.parent / kw[key]
        kw["names"] = [str(n) for n in kw["names"]]
        for key in ("x", "y", "mat_classes"):
            if key in kw:
                kw[key] = tuple(kw[key])
        return cls(**kw)


def zones(cfg: Config) -> list[StoreZone]:
    """The shelf front as cfg.bays equal bays."""
    edges = np.linspace(cfg.x[0], cfg.x[1], cfg.bays + 1)
    return [
        StoreZone(
            id=f"bay{i}", type="shelf", polygon=[(a, cfg.y[0]), (b, cfg.y[0]), (b, cfg.y[1]), (a, cfg.y[1])]
        )
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True))
    ]


def episodes(
    intervals: Sequence[Sequence[float]], gap: float, until: float = float("inf")
) -> list[tuple[float, float]]:
    """Label intervals (s) merged when closer than gap, keeping those that start before until."""
    out: list[list[float]] = []
    for a, b in sorted(tuple(i) for i in intervals if i[0] < until):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def read_labels(cfg: Config, name: str) -> list[tuple[float, float]]:
    """Arm-out intervals in seconds for one video, from its JSON or MERL .mat label file."""
    if (js := cfg.labels / f"{name}.json").is_file():
        return [tuple(i) for i in json.loads(js.read_text())["intervals"]]
    try:
        import scipy.io as sio  # type: ignore[import-untyped]  # only the MERL label files need it
    except ImportError as exc:
        raise ImportError("MERL .mat labels need scipy: pip install -e '.[merl]'") from exc

    tlabs = sio.loadmat(str(cfg.labels / f"{name}_label.mat"))["tlabs"].ravel()
    return [
        (a / 30.0, b / 30.0) for c in cfg.mat_classes for a, b in np.asarray(tlabs[c]).reshape(-1, 2).tolist()
    ]


def score(
    spans: Sequence[tuple[float, float]], eps: Sequence[tuple[float, float]], slack: float
) -> dict[str, int]:
    """Episodes reached by at least one event, and events that fall on an episode."""

    def near(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return a[0] <= b[1] + slack and a[1] >= b[0] - slack

    return {
        "episodes": len(eps),
        "found": sum(any(near(e, s) for s in spans) for e in eps),
        "events": len(spans),
        "on_episode": sum(any(near(e, s) for e in eps) for s in spans),
    }


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def build_rows(
    frames: Iterable[tuple[int, Any]],
    people: Callable[[Any], list[tuple[float, float, float, float]]],
    estimator: Any,
    fps: float,
) -> list[dict[str, Any]]:
    """Per frame: person boxes with anonymous ids (greedy IoU tracking) and each person's body keypoints."""
    rows: list[dict[str, Any]] = []
    prev: dict[int, tuple[float, float, float, float]] = {}
    nxt = 1
    for k, rgb in frames:
        h, w = rgb.shape[:2]
        ids, cur = [], {}
        for box in people(rgb):
            best = max(prev.items(), key=lambda kv: iou(kv[1], box), default=None)
            if best and iou(best[1], box) > 0.3 and best[0] not in cur:
                tid = best[0]
            else:
                tid, nxt = nxt, nxt + 1
            cur[tid] = box
            ids.append(tid)
        prev = cur
        ref = FrameRef(camera_id="eval", epoch=0, seq=k, frame_idx=k, ts=k / fps, width=w, height=h)
        tracks = [
            Track(frame=ref, track_id=t, bbox=b, score=0.9) for t, b in zip(ids, cur.values(), strict=True)
        ]
        poses = estimator.estimate(ref, rgb, tracks) if tracks else []
        rows.append(
            {
                "k": k,
                "w": w,
                "h": h,
                "boxes": list(cur.values()),
                "ids": ids,
                "kps": {str(p.track_id): [p.keypoints[i] for i in BODY] for p in poses},
            }
        )
    return rows


def hand_beyond(body: Sequence[Sequence[float]], extend: float, min_conf: float) -> list[tuple[float, ...]]:
    """Body keypoints (COCO 5..16), each confident wrist moved on along its forearm by extend."""
    out = [tuple(p) for p in body]
    for elbow, wrist in ((3, 5), (2, 4)):
        (ex, ey, ec), (wx, wy, wc) = out[elbow], out[wrist]
        if extend and ec >= min_conf and wc >= min_conf:
            out[wrist] = (wx + extend * (wx - ex), wy + extend * (wy - ey), wc)
    return out


MODES = (
    "off",
    "on",
    "hybrid",
)  # hand from the motion proxy / the pose wrist / the wrist where confident, else the proxy


def replay(
    rows: Sequence[dict[str, Any]],
    read: Callable[[int], Any],
    zs: list[StoreZone],
    fps: float,
    modes: Sequence[str] = MODES,
    min_conf: float = Interaction().wrist_min_conf,
    extend: float = 0.0,
    still: int = 0,
) -> dict[str, list[tuple[float, float]]]:
    """(start, end) s of every reach event per mode, all modes stepped together so each frame is read once."""
    runs = {
        m: (
            MotionInteractionDetector("eval", zs, Interaction(still_pose_frames=still)),
            ShelfChange("eval", "eval", zs),
        )
        for m in modes
    }
    spans: dict[str, list[tuple[float, float]]] = {m: [] for m in modes}

    def take(mode: str, events: Sequence[Event]) -> None:
        spans[mode].extend((e.ts, float(e.data.get("t_end", e.ts))) for e in events)

    for row in rows:
        w, h, k = row["w"], row["h"], row["k"]
        ref = FrameRef(camera_id="eval", epoch=0, seq=k, frame_idx=k, ts=k / fps, width=w, height=h)
        tracks = [
            Track(frame=ref, track_id=t, bbox=tuple(b), score=0.9)
            for t, b in zip(row["ids"], row["boxes"], strict=True)
        ]
        face = [(0.0, 0.0, 0.0)] * 5
        row_kps = {t: hand_beyond(kp, extend, min_conf) for t, kp in row["kps"].items()}
        poses = [
            Pose(frame=ref, track_id=int(t), model_id="rows", keypoints=face + [tuple(p) for p in kp])
            for t, kp in row_kps.items()
        ]
        wrists = wrists_from_poses(poses, w, h, min_conf)
        hybrid = {t: v for t, v in wrists.items() if v is not None}
        img = read(k)
        for mode, (det, change) in runs.items():
            closed = det.update(ref, img, tracks, {"off": None, "on": wrists, "hybrid": hybrid}[mode])
            take(mode, closed)
            change.update(img, det.busy, closed, (), ref.ts, person_boxes(tracks, ref))
    for mode, (det, change) in runs.items():
        last = det.flush()
        take(mode, last)
        change.flush(last)
    return spans


def evaluate(
    cfg: Config,
    rows_by_video: dict[str, list[dict[str, Any]]],
    readers: dict[str, Callable[[int], Any]],
    fps: float,
) -> dict[str, dict[str, int]]:
    """Summed score per mode over the videos."""
    zs = zones(cfg)
    out: dict[str, dict[str, int]] = {m: {} for m in MODES}
    for name, rows in rows_by_video.items():
        eps = episodes(read_labels(cfg, name), cfg.merge_gap_s, cfg.max_s)
        for mode, spans in replay(
            rows, readers[name], zs, fps, extend=cfg.hand_extend, still=cfg.still_frames
        ).items():
            part = score(spans, eps, cfg.slack_s)
            out[mode] = {k: out[mode].get(k, 0) + v for k, v in part.items()}
    return out


def table(result: dict[str, dict[str, int]]) -> str:
    pct = lambda a, b: f"{a}/{b} ({100 * a / max(1, b):.0f}%)"  # noqa: E731
    lines = ["mode | events | event precision | episode recall"]
    for mode, r in result.items():
        lines.append(
            f"{mode} | {r['events']} | {pct(r['on_episode'], r['events'])} | {pct(r['found'], r['episodes'])}"
        )
    return "\n".join(lines)


def reader(cap: Any) -> Callable[[int], Any]:
    """Frame k of an open cv2 capture as RGB."""
    import cv2

    def read(k: int) -> Any:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        return cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB)

    return read


def video_rows(
    cfg: Config, name: str, read: Callable[[int], Any], n_frames: int, fps: float, rebuild: bool
) -> list[dict[str, Any]]:
    """The cached rows of one video, built with the production person detector and RTMPose when missing."""
    path = cfg.cache / f"{name}.json"
    if path.is_file() and not rebuild:
        return json.loads(path.read_text())
    from scs.perception.pose import TopDownPoseEstimator
    from scs.perception.pose_rtmpose import RTMPoseOnnx
    from scs.site.blur_people import PersonBoxes

    person = PersonBoxes()

    def boxes(rgb: Any) -> list[tuple[float, float, float, float]]:
        return [(x, y, x + w, y + h) for (x, y, w, h), _ in person(rgb[:, :, ::-1]) if w * h > MIN_BOX_AREA]

    frames = ((k, read(k)) for k in range(0, min(n_frames, int(cfg.max_s * fps)), cfg.step))
    rows = build_rows(frames, boxes, TopDownPoseEstimator(RTMPoseOnnx()), fps)
    path.write_text(json.dumps(rows, default=float))
    return rows


def main(argv: list[str] | None = None) -> int:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("--rebuild", action="store_true", help="recompute the cached boxes and keypoints")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    cfg.cache.mkdir(parents=True, exist_ok=True)
    rows_by: dict[str, list[dict[str, Any]]] = {}
    readers: dict[str, Callable[[int], Any]] = {}
    fps = 30.0
    for name in cfg.names:
        cap = cv2.VideoCapture(str(cfg.videos / cfg.video_pattern.format(name=name)))
        fps = cap.get(cv2.CAP_PROP_FPS)

        read = reader(cap)
        readers[name] = read
        rows_by[name] = video_rows(cfg, name, read, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps, args.rebuild)
    print(table(evaluate(cfg, rows_by, readers, fps)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
