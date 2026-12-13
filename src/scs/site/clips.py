"""Event clip export and the labeling manifest: cuts each pickup candidate out of recorded segments
without re-encoding, blurs if configured, and logs one self-contained JSONL line per clip.

Clips are cut by stream copy from the concatenated overlapping segments, starting exactly on the first
segment's last keyframe at or before t0 (ffmpeg's own copy-mode seek snaps inconsistently), so the
pre-roll is always complete and the clip's true start is known. A manifest line carries everything a labeler
needs to name the SKU without the event DB: store, camera, zone, aisle, planogram, the planogram's candidate
SKUs, anonymous track id, event offsets into the clip and the model's auto label (labeling.py). Readers
dedupe by clip_id, so a crash between writing the line and marking the job done only causes a harmless
duplicate."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scs.app.evidence import atomic_ffmpeg
from scs.app.source import FFPROBE
from scs.contracts import Event
from scs.site.audit import Audit, Quarantined, audit_clip
from scs.site.blur import MODEL_PATH, FaceBlurrer, HwVideoError, YuNetFaces, blur_video, video_stream
from scs.site.blur_people import PersonBoxes, StoredPeople
from scs.site.config import StoreConfig
from scs.site.eventlog import ClipJob, EventLog
from scs.site.hwdetect import DetectorSelector
from scs.site.hwvideo import CPU, VideoSelector
from scs.site.labeling import auto_label, enqueue
from scs.site.recorder import Segment, segments_between

MANIFEST_SCHEMA = "scs.site.manifest/3"  # /2 adds sku_candidates, /3 the shelf action and shelf_event
FOOTAGE_GRACE_S = 5.0  # wait this long past a segment's nominal end for ffmpeg to close it


def keyframes(path: Path) -> list[float]:
    """Keyframe times of a segment in seconds from its first packet (packet flags only, no decoding)."""
    out = subprocess.run([FFPROBE, *"-v error -select_streams v:0 -of csv=p=0".split(),  # noqa: S603
                          "-show_entries", "packet=pts_time,flags", str(path)],
                         capture_output=True, text=True, check=True, timeout=60)
    rows = [line.split(",") for line in out.stdout.split()]
    ts = sorted(float(r[0]) for r in rows if len(r) > 1 and r[0] != "N/A" and r[1].startswith("K"))
    return [t - ts[0] for t in ts]


def cut_clip(segs: list[Segment], t0: float, t1: float, out: Path) -> tuple[float, float]:
    """Stream-copy [t0, t1] from contiguous segments into an MP4; returns the (start, end) it covers."""
    if not segs:
        raise FileNotFoundError("no recorded footage in the clip window")
    end = min(t1, segs[-1].t1)
    kf = max((k for k in keyframes(segs[0].path) if k <= t0 - segs[0].t0 + 1e-3), default=0.0)
    lst = out.with_name(f".{out.stem}.{os.getpid()}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("".join(f"file '{s.path.resolve()}'\n" for s in segs))
    hevc = video_stream(segs[0].path)["codec_name"] == "hevc"
    tag = ["-tag:v", "hvc1"] if hevc else []  # the HEVC tag browsers can play
    try:
        atomic_ffmpeg(["-f", "concat", "-safe", "0", "-ss", f"{kf:.3f}", "-i", str(lst),
                       "-t", f"{end - segs[0].t0 - kf:.3f}", *"-map 0:v:0 -an -c copy".split(), *tag,
                       *"-movflags +faststart".split()], out)  # -avoid_negative_ts keeps seeked-past packets
    finally:
        lst.unlink(missing_ok=True)
    return segs[0].t0 + kf, end


def clip_path(store_dir: Path, e: Event) -> Path:
    day = time.strftime("%Y%m%d", time.gmtime(e.ts))
    return store_dir / "clips" / day / f"{e.camera_id}_{e.event_id}.mp4"


def quarantine_path(store_dir: Path, e: Event) -> Path:
    return store_dir / "quarantine" / clip_path(store_dir, e).relative_to(store_dir / "clips")


def manifest_path(store_dir: Path, ts: float) -> Path:
    return store_dir / "manifests" / f"{time.strftime('%Y-%m-%d', time.gmtime(ts))}.jsonl"


def manifest_record(cfg: StoreConfig, e: Event, clip: Path, t0: float, t1: float, blurred: bool) -> dict:
    cam = cfg.camera(e.camera_id)
    zone = next((z for z in cam.zones if z.id == e.zone_id), None)
    t_end = float(e.data.get("t_end", e.ts))
    return {
        "schema": MANIFEST_SCHEMA, "clip_id": e.event_id, "store_id": cfg.site_id, "camera_id": e.camera_id,
        "camera_role": cam.role, "zone_id": e.zone_id, "zone_type": zone.type.value if zone else None,
        "aisle": zone.aisle if zone else None, "planogram": zone.planogram if zone else None,
        "sku_candidates": cfg.planograms.get(zone.planogram, []) if zone and zone.planogram else [],
        "track_id": e.track_id, "event_type": e.type.value, "kind": e.data.get("kind"),
        "hands": e.data.get("hands", []), "confidence": e.confidence, "t_event": e.ts, "t_end": t_end,
        "clip": str(clip.relative_to(cfg.store_dir)), "clip_t0": t0, "clip_t1": t1,
        "event_offset_s": round(e.ts - t0, 3), "end_offset_s": round(t_end - t0, 3), "face_blurred": blurred,
        "action": e.data.get("action"), "shelf_event": e.data.get("shelf_event"),
    }


def append_manifest(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_manifest(paths: Iterable[Path]) -> list[dict]:
    """Manifest records across files, one per clip_id (the last line wins)."""
    recs: dict[str, dict] = {}
    for p in sorted(paths):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["clip_id"]] = r
    return list(recs.values())


def export_clip(cfg: StoreConfig, e: Event, job: ClipJob, make_blurrer: Callable[[], FaceBlurrer],
                video: VideoSelector, people: list | None = None,
                audit: Callable[[Path, list], Audit] | None = None) -> dict:
    """Cut, blur and return the manifest record of one clip; no unblurred bytes ever sit at its final path.
    A hardware decoder or encoder that fails on the clip costs nothing: it is redone on the CPU path."""
    out = clip_path(cfg.store_dir, e)
    cut = out.with_name(f".{out.stem}.cut")  # the unblurred cut never sits at a path upload can see
    blur = cfg.privacy.blur_faces_on_export
    try:
        segs = segments_between(cfg.store_dir, job.camera_id, cfg.recording.segment_s, job.t0, job.t1)
        t0, t1 = cut_clip(segs, job.t0, job.t1, cut)

        def blurrer() -> FaceBlurrer:
            """A fresh blurrer; its person source reads the live path's stored boxes, D-FINE only for gaps."""
            b = make_blurrer()
            if people and b.people is not None:
                num, den = (video_stream(cut).get("avg_frame_rate") or "15/1").split("/")
                b.people = StoredPeople(people, t0, float(num) / float(den or 1) or 15.0, b.people)
            return b

        if blur:
            path = video.get()
            used = blurrer()
            try:
                blur_video(cut, out, used, path)
            except HwVideoError as ex:
                out.unlink(missing_ok=True)
                used = blurrer()  # a fresh blurrer: its hold state is per clip
                blur_video(cut, out, used, CPU)
                video.demote(path, str(ex))  # only once the CPU path proved the clip, not the GPU, was fine
            cut.unlink()
            p = cfg.privacy
            res = (audit or (lambda c, t: audit_clip(c, t, p.audit_every, p.audit_conf, p.blur_work_side)))(
                out, used.trail)
            if res.faces:  # the last line of defence: a face survived, so the clip never reaches clips/
                held = quarantine_path(cfg.store_dir, e)
                held.parent.mkdir(parents=True, exist_ok=True)
                os.replace(out, held)
                raise Quarantined(f"face survived the blur (confidence {res.worst:.2f} after {res.sampled} "
                                  f"audited frames)", held, res)
        else:
            os.replace(cut, out)
        rec = manifest_record(cfg, e, out, t0, t1, blur)
        if blur:
            rec["audit"] = {"every": p.audit_every, "sampled": res.sampled, "frames": res.frames,
                            "ms_per_frame": round(res.ms_per_frame, 1)}
        return rec
    except Quarantined:
        raise
    except BaseException:
        out.unlink(missing_ok=True)  # never leave an unblurred cut behind
        cut.unlink(missing_ok=True)
        raise


def default_blurrer(cfg: StoreConfig, detector: DetectorSelector | None = None) -> FaceBlurrer:
    """The production blurrer for this store's privacy settings: YuNet faces plus the person-head fallback."""
    p = cfg.privacy
    detector = detector or DetectorSelector(MODEL_PATH, "cpu", lambda _: None)
    yunet = YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf, MODEL_PATH, detector.get(),
                       detector.demote)
    people = PersonBoxes(p.blur_people_conf) if p.blur_people == "dfine" else None
    return FaceBlurrer(yunet, p.blur_hold_frames, people=people, people_every=p.blur_people_every)


def process_due(cfg: StoreConfig, log: EventLog, now: float, say: Callable[[str], None] = print,
                blurrer: Callable[[], FaceBlurrer] | None = None, max_attempts: int = 5,
                video: VideoSelector | None = None, detector: DetectorSelector | None = None) -> int:
    """Export every clip whose post-roll is on disk, privacy.blur_workers at a time; returns how many
    were written. Database and manifest writes stay on this thread."""
    p = cfg.privacy
    detector = detector or DetectorSelector(MODEL_PATH, "cpu", lambda _: None)

    make = blurrer or (lambda: default_blurrer(cfg, detector))
    video = video or VideoSelector("cpu", say)
    jobs = log.due_clips(now - cfg.recording.segment_s - FOOTAGE_GRACE_S, max_attempts)
    done = 0
    with ThreadPoolExecutor(p.blur_workers) as pool:
        futures = {}
        for job in jobs:
            log.clip_attempt(job.event_id)
            e = log.event(job.event_id)
            stored = log.people_between(job.camera_id, job.t0 - 1, job.t1 + 1)
            futures[pool.submit(export_clip, cfg, e, job, make, video, stored)] = (job, e)
        for fut in as_completed(futures):
            job, e = futures[fut]
            try:
                rec, reason = auto_label(cfg, fut.result())
                if reason:
                    enqueue(cfg.store_dir, rec, reason)  # queued first: a retry re-queues, never drops
                append_manifest(manifest_path(cfg.store_dir, e.ts), rec)
                log.clip_done(job.event_id, clip_path(cfg.store_dir, e))
                done += 1
            except Quarantined as q:
                log.clip_quarantined(job.event_id, str(q), q.path)
                say(f"[clips] QUARANTINED {job.event_id}: {q} -> {q.path}")
            except Exception as ex:  # noqa: BLE001 (one bad clip must not stop the queue)
                final = job.attempts + 1 >= max_attempts
                log.clip_failed(job.event_id, f"{type(ex).__name__}: {ex}", final)
                say(f"[clips] {job.event_id} {'failed' if final else 'will retry'}: {ex}")
    return done


def run(cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print,
        poll_s: float = 5.0) -> None:
    """The `clips` role: export due clips until `stop`."""
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    video = VideoSelector(cfg.privacy.blur_video_path, say, state_file=cfg.store_dir / "state" / "video.json")
    video.get()  # probe and announce at start, not in the middle of the first clip
    detector = DetectorSelector(MODEL_PATH, cfg.privacy.blur_detector, say,
                                state_file=cfg.store_dir / "state" / "detector.json")
    detector.get()
    while not stop.is_set():
        if n := process_due(cfg, log, time.time(), say, video=video, detector=detector):
            say(f"[clips] exported {n}")
        stop.wait(poll_s)
