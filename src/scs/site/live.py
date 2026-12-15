"""The live inference role: decodes the analytics cameras, detects and tracks people, gates pose to
shelves and emits pickup-candidate and dwell events, spending GPU only where a hand can reach a shelf.

This module only wires existing parts: T02 `CameraManager` + `RtspSource` (NVDEC decode,
reconnect, deadline batching across cameras), T03 `make_detector` with one tracker per camera,
and T04's zone gate, top-down estimator and causal smoother. Pose crops from every camera in a
batch share one backend call (`estimate_many` when the estimator has it, ARCHITECTURE D9), because
per-camera calls are dominated by launch and sync overhead (T04 report). Detection runs at
`detect_fps` per camera rather than the camera frame rate, and skipped frames are never colour
converted. Events and their clip jobs commit in one transaction, and a status snapshot is written
atomically for the dashboard, so the GPU process never serves HTTP.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scs.contracts import Event, FrameRef, Pose, Track
from scs.perception.base import Detector, Tracker
from scs.perception.pose import TopDownPoseEstimator
from scs.perception.pose_gate import gate_tracks
from scs.perception.pose_smooth import LivePoseSmoother
from scs.site.candidates import CandidateQueue, median_wrist_speed
from scs.site.config import StoreCamera, StoreConfig
from scs.site.eventlog import EventLog
from scs.site.interaction import ShelfInteractionDetector, ZoneDwell
from scs.site.shadow_merge import HeldMerge
from scs.site.shelf import MotionInteractionDetector, ShelfChange, covered_zones, person_boxes
from scs.site.wrists import wrists_from_poses

logger = logging.getLogger(__name__)
COUNTERS = ("analysed", "detections", "poses", "events")


@dataclass
class CameraState:
    cam: StoreCamera
    frame_s: float  # nominal camera frame interval, for the detect-rate throttle
    tracker: Tracker
    smoother: LivePoseSmoother | None  # None = no pose on this camera
    shelf: ShelfInteractionDetector | None
    motion: MotionInteractionDetector | None
    change: ShelfChange
    dwell: ZoneDwell
    wrists: bool = False  # the hand comes from the pose model's wrist (motion path only)
    shadow: MotionInteractionDetector | None = None  # pose-wrist path: logged, never emitted
    shadow_change: ShelfChange | None = None  # its own typed events, classified in line, never emitted
    merge: HeldMerge | None = None  # joins the shadow's split typed events (shadow_merge_held_s > 0)
    epoch: int = -1
    next_ts: float = -math.inf
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))
    wrist_log: deque[tuple[float, dict[int, tuple[float, float] | None]]] = field(
        default_factory=lambda: deque(maxlen=900)
    )  # (ts, wrists) of the shadow path, for the labelling queue's wrist speed


class LiveService:
    """Frame batches in, events out. Pure wiring, so tests drive it with fake detectors and pose backends."""

    def __init__(
        self,
        cfg: StoreConfig,
        detector: Detector,
        tracker_factory: Callable[[], Tracker],
        estimator: TopDownPoseEstimator | None,
        log: EventLog,
    ) -> None:
        self.cfg, self.detector, self.estimator, self.log = cfg, detector, estimator, log
        self.tracker_factory = tracker_factory
        self.shelf_pool = ThreadPoolExecutor(1, "shelf")  # before/after classification, off the frame loop
        self.unresolved: dict[tuple[str, str, str], int] = {}  # (camera, zone, reason) -> dropped reaches
        self.gate_types = frozenset(cfg.interaction.zone_types)
        self.cams = {c.camera_id: self._fresh(c, 0) for c in cfg.cameras if c.analytics}

    def _fresh(self, cam: StoreCamera, epoch: int) -> CameraState:
        zones = list(cam.zones)
        ic = self.cfg.interaction
        posed = cam.pose and self.estimator is not None
        pose_on = posed and not ic.pose_wrists  # no pose, or only for the wrist: box + motion
        shadowed = ic.shadow_wrists and self.estimator is not None and not ic.pose_wrists
        wrist_log: deque[tuple[float, dict[int, tuple[float, float] | None]]] = deque(maxlen=900)
        return CameraState(
            cam,
            1.0 / self.cfg.profile(cam).main_stream.fps,
            self.tracker_factory(),
            LivePoseSmoother() if pose_on else None,
            ShelfInteractionDetector(cam.camera_id, zones, ic, epoch) if pose_on else None,
            None if pose_on else MotionInteractionDetector(cam.camera_id, zones, ic, epoch),
            ShelfChange(
                self.cfg.site_id,
                cam.camera_id,
                zones,
                cam.zones_version,
                pool=self.shelf_pool,
                emit_never_cleared=ic.emit_never_cleared,
                on_never_cleared=self._candidates(cam, wrist_log),
            ),
            ZoneDwell(cam.camera_id, zones, epoch),
            wrists=posed and ic.pose_wrists,
            shadow=MotionInteractionDetector(cam.camera_id, zones, ic, epoch) if shadowed else None,
            shadow_change=ShelfChange(
                self.cfg.site_id,
                cam.camera_id,
                zones,
                cam.zones_version,
                emit_never_cleared=ic.emit_never_cleared,
            )
            if shadowed
            else None,
            merge=HeldMerge(ic.shadow_merge_held_s, zones)
            if shadowed and ic.shadow_merge_held_s > 0
            else None,
            wrist_log=wrist_log,
        )

    def _candidates(self, cam: StoreCamera, wrist_log: Any) -> Callable[..., None] | None:
        """Queues each never_cleared reach for labelling (features, blurred thumbnail); None when off."""
        if not self.cfg.interaction.queue_never_cleared:
            return None
        root = self.cfg.store_dir / "labelling" / "never_cleared" / cam.camera_id
        queue = CandidateQueue(root, self.cfg.privacy.blur_faces_on_export)

        def offer(e: Event, img: Any, people: Any, zone: Any, crops: Any) -> None:
            end = float(e.data.get("t_end", e.ts))
            speed = None if e.track_id is None else median_wrist_speed(wrist_log, e.track_id, e.ts, end)
            queue.add(e, img, people, zone, crops, speed)

        return offer

    def due(self, ref: FrameRef) -> bool:
        """Should this frame be analysed? Handles reconnects (new epoch) and the detect-rate throttle."""
        st = self.cams.get(ref.camera_id)
        if st is None:
            return False
        if ref.epoch != st.epoch:
            if st.epoch >= 0:  # a reconnect is a discontinuity: close what was open, restart tracks
                self.commit(self._closing(st))
                counts = st.counts
                self._take_unresolved(ref.camera_id, st)
                st = self.cams[ref.camera_id] = self._fresh(st.cam, ref.epoch)
                st.counts = counts
            st.epoch = ref.epoch
        if ref.ts + 0.5 * st.frame_s < st.next_ts:
            return False
        st.next_ts = max(st.next_ts + 1.0 / self.cfg.inference.detect_fps, ref.ts)
        return True

    def step(self, batch: Sequence[tuple[FrameRef, Any]]) -> list[Event]:
        """Analyse a batch of frames that passed `due` (at most one per camera) and commit the events."""
        if not batch:
            return []
        events: list[Event] = []
        posed: list[tuple[CameraState, FrameRef, Any, list[Track]]] = []
        moving: list[tuple[CameraState, FrameRef, Any, list[Track]]] = []
        for (ref, img), dets in zip(batch, self.detector.detect(list(batch)), strict=True):
            st = self.cams[ref.camera_id]
            tracks = st.tracker.update(dets, img)
            floor = self.cfg.privacy.blur_people_conf  # clip export blurs heads from these, empty frames too
            self.log.add_people(
                ref.camera_id, ref.ts, ref.width, ref.height, [d.bbox for d in dets if d.score >= floor]
            )
            events += st.dwell.update(ref.ts, tracks)
            st.counts["analysed"] += 1
            st.counts["detections"] += len(dets)
            if st.smoother is not None:
                posed.append((st, ref, img, tracks))
            elif st.motion is not None:
                moving.append((st, ref, img, tracks))
        for (st, ref, img, tracks), wrists in zip(moving, self._wrists(moving), strict=True):
            assert st.motion is not None
            closed = st.motion.update(ref, img, tracks, wrists if st.wrists else None)
            typed = st.change.update(img, st.motion.busy, closed, ts=ref.ts, people=person_boxes(tracks, ref))
            events += typed
            self._shadow(st, ref, img, tracks, wrists, closed, typed)
        shadowed = [item for item in posed if item[0].shadow is not None]
        seen = {item[1].camera_id: w for item, w in zip(shadowed, self._wrists(shadowed), strict=True)}
        for (st, ref, img, tracks), poses in zip(posed, self._poses(posed), strict=True):
            assert st.shelf is not None
            closed = st.shelf.update(ref, poses, tracks)
            typed = st.change.update(
                img,
                {zid for (_, zid) in st.shelf.visits},
                closed,
                covered_zones(st.cam.zones, tracks, ref),
                ref.ts,
            )
            events += typed
            self._shadow(st, ref, img, tracks, seen.get(ref.camera_id), closed, typed)
        self.commit(events)
        return events

    @staticmethod
    def _shadow(
        st: CameraState,
        ref: FrameRef,
        img: Any,
        tracks: list[Track],
        wrists: dict[int, tuple[float, float] | None] | None,
        production: list[Event],
        typed: list[Event],
    ) -> None:
        """Runs the pose-wrist reach path, and its touch, pickup and put_back events, on the frame production
        just saw and logs both streams, anonymous track ids only. It changes nothing production emits; any
        failure switches it off for the camera."""
        if st.shadow is None or st.shadow_change is None:
            return
        if wrists is not None:
            st.wrist_log.append((ref.ts, wrists))
        try:
            shadow = st.shadow.update(ref, img, tracks, wrists)
            shadow_typed = st.shadow_change.update(
                img, st.shadow.busy, shadow, ts=ref.ts, people=person_boxes(tracks, ref)
            )
            if st.merge is not None:
                st.merge.see(ref.ts, wrists)
                shadow_typed = st.merge.push(ref.ts, shadow_typed)
        except Exception:  # noqa: BLE001 (a shadow fault must never reach production)
            logger.warning("shadow path failed, switched off for %s", ref.camera_id, exc_info=True)
            st.shadow = st.shadow_change = None
            return
        LiveService._log_shadow(production, shadow, typed, shadow_typed)

    @staticmethod
    def _log_shadow(
        production: Sequence[Event],
        shadow: Sequence[Event],
        production_typed: Sequence[Event] = (),
        shadow_typed: Sequence[Event] = (),
    ) -> None:
        """One json line per reach or typed event: its stream, its kind and, for a typed one, its action."""
        for stream, kind, events in (
            ("production", "reach", production),
            ("pose_wrist", "reach", shadow),
            ("production", "typed", production_typed),
            ("pose_wrist", "typed", shadow_typed),
        ):
            for e in events:
                line: dict[str, Any] = {
                    "stream": stream,
                    "kind": kind,
                    "camera": e.camera_id,
                    "zone": e.zone_id,
                }
                line |= {"track": e.track_id, "ts": e.ts, "t_end": e.data.get("t_end", e.ts)}
                if kind == "typed":
                    line["action"] = e.data.get("action")
                logger.info("shadow %s", json.dumps(line))

    def _wrists(
        self, items: list[tuple[CameraState, FrameRef, Any, list[Track]]]
    ) -> list[dict[int, tuple[float, float] | None] | None]:
        """Each wrist camera's extended wrist per gated person, from one batched pose call for the frame.
        Fails closed: if pose fails the hand detector (or the motion proxy) carries on as if it were off."""
        out: list[dict[int, tuple[float, float] | None] | None] = [None] * len(items)
        asked = [k for k, item in enumerate(items) if item[0].wrists or item[0].shadow is not None]
        if not asked or self.estimator is None:
            return out
        jobs = [
            (items[k][1], items[k][2], gate_tracks(items[k][3], items[k][0].cam.zones, self.gate_types))
            for k in asked
        ]
        try:
            many = getattr(self.estimator, "estimate_many", None)
            raw = many(jobs) if many else [self.estimator.estimate(*j) for j in jobs]
        except Exception:  # noqa: BLE001 (whatever the backend raised, the wrist is simply absent this frame)
            logger.warning("pose failed, using the hand detector", exc_info=True)
            return out
        for k, poses in zip(asked, raw, strict=True):
            st, ref = items[k][0], items[k][1]
            st.counts["poses"] += len(poses)
            ic = self.cfg.interaction
            out[k] = wrists_from_poses(poses, ref.width, ref.height, ic.wrist_min_conf, ic.pose_wrist_extend)
        return out

    def _poses(self, items: list[tuple[CameraState, FrameRef, Any, list[Track]]]) -> list[list[Pose]]:
        """Gate to interaction zones, one batched pose call for all cameras, causal smoothing per camera."""
        if not items or self.estimator is None:
            return [[] for _ in items]
        jobs = [
            (ref, img, gate_tracks(tracks, st.cam.zones, self.gate_types)) for st, ref, img, tracks in items
        ]
        many = getattr(self.estimator, "estimate_many", None)
        raw = many(jobs) if many else [self.estimator.estimate(*j) for j in jobs]
        out = []
        for (st, _, _, tracks), poses in zip(items, raw, strict=True):
            smoother = st.smoother
            assert smoother is not None
            out.append([smoother.update(p).smoothed for p in poses])
            st.counts["poses"] += len(poses)
            live = {t.track_id for t in tracks if t.state != "lost"}
            for tid in [t for t in smoother.track_ids() if t not in live]:
                smoother.drop(tid)
        return out

    def commit(self, events: list[Event]) -> None:
        if not events:
            return
        windows = {
            e.event_id: (e.data["clip_window"][0], e.data["clip_window"][1])
            for e in events
            if "clip_window" in e.data
        }
        self.log.add(events, windows)
        for e in events:
            self.cams[e.camera_id].counts["events"] += 1

    def flush(self) -> None:
        for st in self.cams.values():
            self.commit(self._closing(st))

    @staticmethod
    def _closing(st: CameraState) -> list[Event]:
        """Reconnect or shutdown: every open reach and dwell closes; reaches cut short have no after-view."""
        reaches = (st.shelf.flush() if st.shelf else []) + (st.motion.flush() if st.motion else [])
        typed = st.change.flush(reaches)
        if st.shadow is not None and st.shadow_change is not None:
            try:
                closed = st.shadow.flush()
                held = st.shadow_change.flush(closed)
                if st.merge is not None:
                    held = st.merge.push(math.inf, held) + st.merge.flush()
                LiveService._log_shadow(reaches, closed, typed, held)
            except Exception:  # noqa: BLE001 (a shadow fault must never reach production)
                logger.warning("shadow flush failed, switched off for %s", st.cam.camera_id, exc_info=True)
                st.shadow = st.shadow_change = None
        return typed + st.dwell.flush()

    def _take_unresolved(self, camera: str, st: CameraState) -> None:
        for (zone, reason), n in st.change.dropped.items():
            key = (camera, zone, reason)
            self.unresolved[key] = self.unresolved.get(key, 0) + n
        st.change.dropped = {}

    def snapshot(self, ingest: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        ingest = ingest or {}
        model = getattr(self.detector, "model_id", type(self.detector).__name__)
        unresolved = dict(self.unresolved)
        for cid, st in self.cams.items():
            for (zone, reason), n in st.change.dropped.items():
                key = (cid, zone, reason)
                unresolved[key] = unresolved.get(key, 0) + n
        return {
            "ts": time.time(),
            "detector": model,
            "shelf_unresolved": [
                {"camera": c, "zone": z, "reason": r, "count": n}
                for (c, z, r), n in sorted(unresolved.items())
            ],
            "cameras": {
                cid: {"epoch": st.epoch, **st.counts, "ingest": ingest.get(cid, {})}
                for cid, st in self.cams.items()
            },
        }


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, default=str))
    os.replace(tmp, path)


def load_object(spec: str) -> Any:
    """`package.module:Name` -> the object, so pose backends are chosen in config, not code."""
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)


def tracker_factory(cfg: StoreConfig) -> Callable[[], Tracker]:
    fps = cfg.inference.detect_fps
    if cfg.inference.tracker == "bytetrack":
        from scs.perception.track_bytetrack import ByteTrackConfig, ByteTracker

        return lambda: ByteTracker(ByteTrackConfig(frame_rate=fps), id_start=secrets.randbits(30))
    from scs.perception.track_botsort import AppearanceTrackConfig, AppearanceTracker

    return lambda: AppearanceTracker(  # re-ID memory off (privacy); ids start at a random offset per run
        AppearanceTrackConfig(frame_rate=fps), id_start=secrets.randbits(30)
    )


def pose_estimator(cfg: StoreConfig) -> TopDownPoseEstimator | None:
    if not any(c.pose for c in cfg.cameras):
        return None
    return TopDownPoseEstimator(load_object(cfg.inference.pose_backend)(**cfg.inference.pose_kwargs))


def run(
    cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print, snapshot_s: float = 5.0
) -> None:
    """The `live` role (GPU): runs until `stop`, writing events, clip jobs and <store>/state/live.json."""
    from scs.ingest.convert import Output, convert
    from scs.ingest.manager import CameraManager
    from scs.ingest.sources import RtspSource
    from scs.perception.detect import make_detector

    inf = cfg.inference
    svc = LiveService(
        cfg,
        make_detector(inf.detector, **inf.detector_kwargs),
        tracker_factory(cfg),
        pose_estimator(cfg),
        EventLog(cfg.store_dir / "db" / "events.sqlite"),
    )
    output: Output = "numpy" if inf.decode == "software" else "torch"
    manager = CameraManager(
        [
            RtspSource(c.camera_id, url_env=c.rtsp_main_env, decode=inf.decode)
            for c in cfg.cameras
            if c.analytics
        ]
    ).start()
    state = cfg.store_dir / "state" / "live.json"
    say(f"[live] {len(svc.cams)} cameras, detect {inf.detect_fps} fps, {svc.snapshot()['detector']}")
    last = 0.0
    try:
        while not stop.is_set():
            raw = manager.next_batch(inf.batch_deadline_s, inf.max_batch, output="raw")
            svc.step([(ref, convert(img, output)) for ref, img in raw if svc.due(ref)])
            if time.monotonic() - last > snapshot_s:
                write_json_atomic(state, svc.snapshot(manager.snapshot()))
                last = time.monotonic()
    finally:
        svc.flush()
        manager.close()
