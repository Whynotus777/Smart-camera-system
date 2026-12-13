"""Privacy end to end on the CPU: moving faces and people through ingest, tracking, blurred export and upload.

A synthetic video goes through ingest, motion detection, tracking, recording, clip export and an upload stub;
no face, audio or stable track id may come out."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from site_helpers import need_ffmpeg

from scs.contracts import Detection, Event, EventType
from scs.ingest.sources import FileSource
from scs.perception.track_bytetrack import ByteTracker
from scs.site.blur import MODEL_PATH
from scs.site.clips import manifest_path, process_due, read_manifest
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.live import tracker_factory
from scs.site.upload import LocalDirStorage, exportable, upload_pending

W, H, FPS, SECONDS = 640, 360, 10, 8
ENC = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-g", str(FPS), "-pix_fmt", "yuv420p"]
# (x at t=0, x at the end, y, face radius): two faces drifting in opposite directions
FACES = [(120, 220, 110, 34), (520, 420, 130, 30)]


def face_box(i: int, n: int = len(FACES), frames: int = FPS * SECONDS) -> list[tuple[int, int, int, int]]:
    out = []
    for x0, x1, y, r in FACES[:n]:
        cx = round(x0 + (x1 - x0) * i / (frames - 1))
        out.append((cx - r, y - round(1.25 * r), 2 * r, round(2.5 * r)))
    return out


def draw_face(img: np.ndarray, cx: int, cy: int, r: int) -> None:
    cv2.ellipse(img, (cx, cy), (r, int(r * 1.25)), 0, 0, 360, (150, 170, 220), -1)
    cv2.ellipse(img, (cx, cy - int(r * 0.9)), (r, int(r * 0.55)), 0, 180, 360, (30, 30, 40), -1)
    for dx in (-0.4, 0.4):
        cv2.ellipse(img, (cx + int(dx * r), cy - int(r * 0.2)), (int(r * 0.2), int(r * 0.11)), 0, 0, 360,
                    (255, 255, 255), -1)
        cv2.circle(img, (cx + int(dx * r), cy - int(r * 0.2)), int(r * 0.07), (20, 20, 20), -1)
    cv2.line(img, (cx, cy - int(r * 0.1)), (cx - int(r * 0.08), cy + int(r * 0.3)), (110, 130, 180), 2)
    cv2.ellipse(img, (cx, cy + int(r * 0.55)), (int(r * 0.35), int(r * 0.12)), 0, 0, 180, (60, 60, 160), 3)


def render(i: int, bg: np.ndarray) -> np.ndarray:
    img = bg.copy()
    for (x, y, w, _), (_, _, _, r) in zip(face_box(i), FACES, strict=True):
        cx, cy = x + w // 2, y + round(1.25 * r)
        top = cy + round(1.25 * r)
        cv2.rectangle(img, (cx - 45, top), (cx + 45, top + 130), (120, 60, 30), -1)
        draw_face(img, cx, cy, r)
    return img


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The scene as H.264 with a sine audio track, so the test can prove the audio never leaves the box."""
    ff = need_ffmpeg()
    d = tmp_path_factory.mktemp("scene")
    bg = cv2.GaussianBlur(np.random.default_rng(1).integers(60, 140, (H, W, 3), dtype=np.uint8), (0, 0), 3)
    raw = d / "scene.avi"
    out = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(FPS * SECONDS):
        out.write(render(i, bg))
    out.release()
    path = d / "scene.mp4"
    subprocess.run([ff, "-v", "error", "-y", "-i", str(raw), "-f", "lavfi", "-i", f"sine=duration={SECONDS}",  # noqa: S603
                    *ENC, "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def audio_streams(path: Path) -> list[str]:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout  # noqa: S603
    return [s["codec_type"] for s in json.loads(out)["streams"] if s["codec_type"] == "audio"]


def ingest_and_track(path: Path, tracker: ByteTracker) -> tuple[list[np.ndarray], set[int]]:
    """Real FileSource ingest, a frame-difference person detector and the tracker; returns frames and ids."""
    frames, ids, prev = [], set(), []
    with FileSource(path, "cam01", backend="pyav", decode="software", queue_size=1000) as src:
        for ref, img in src.frames():
            frames.append(img)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            prev.append(gray)
            if len(prev) <= 3:
                continue
            mask = (cv2.absdiff(gray, prev[-4]) > 25).astype(np.uint8)
            mask = cv2.dilate(mask, np.ones((31, 31), np.uint8))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            dets = []
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if w * h > 4000:
                    dets.append(Detection(frame=ref, bbox=(x, y, min(x + w, W), min(y + h, H)), score=0.9))
            ids |= {t.track_id for t in tracker.update(dets, img)}
    return frames, ids


def sharpness(img: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x, y, w, h = box
    g = cv2.cvtColor(img[y + h // 10:y + h - h // 10, x + w // 10:x + w - w // 10], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def read_all(path: Path) -> list[np.ndarray]:
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames
        frames.append(f)


def test_no_face_audio_or_stable_track_id_leaves_the_box(cfg: StoreConfig, source: Path, tmp_path: Path):
    if not MODEL_PATH.is_file():
        pytest.skip("run python -m scs.site fetch-models")
    assert audio_streams(source) == ["audio"]  # the input does carry audio

    # ingest -> detect -> track, run twice with fresh trackers like two process starts
    make = tracker_factory(cfg)
    frames, run1 = ingest_and_track(source, make())
    _, run2 = ingest_and_track(source, make())
    assert len(frames) == FPS * SECONDS and len(run1) >= 2 and len(run2) >= 2
    assert run1.isdisjoint(run2), "track ids repeat across restarts: they could link a person between runs"

    # record (stream copy without audio, as the recorder does) and export a blurred clip for a tracked person
    t0 = float(int(time.time()) // 2 * 2 - 600)
    for i in range(SECONDS // 2):
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t0 + 2 * i))
        seg = cfg.store_dir / "segments" / "cam01" / f"cam01_{stamp}.ts"
        seg.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(2 * i), "-t", "2", "-i", str(source),  # noqa: S603, S607
                        "-an", *ENC, "-f", "mpegts", str(seg)], check=True)
    cfg = cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})
    tid = min(run1)
    log = EventLog(cfg.store_dir / "db" / "events.sqlite")
    ev = Event(event_id="evt1", type=EventType.SHELF_INTERACTION, camera_id="cam01", ts=t0 + 3.5,
               track_id=tid,
               zone_id="s1", confidence=0.8, source="test",
               data={"kind": "pickup_candidate", "t_end": t0 + 4.5, "hands": ["left"]})
    log.add([ev], {"evt1": (t0 + 2.5, t0 + 5.5)})
    assert process_due(cfg, log, time.time()) == 1  # default blurrer: the configured YuNet

    # upload stub: a local object store; only what the manifest vouches for as blurred may go
    (rec,) = read_manifest([manifest_path(cfg.store_dir, ev.ts)])
    assert rec["face_blurred"] is True and rec["track_id"] == tid
    assert not {"name", "face", "embedding", "identity", "person_id", "audio"} & set(rec)
    bucket = tmp_path / "bucket"
    upload_pending(cfg, LocalDirStorage(bucket))
    clips = list(bucket.rglob("*.mp4"))
    assert [str(p.relative_to(bucket)) for p in clips] == [f"{cfg.site_id}/{rec['clip']}"]
    assert rec["clip"] in exportable(cfg, [rec])
    assert all(audio_streams(p) == [] for p in [*clips, *cfg.store_dir.glob("segments/cam01/*.ts")])

    # no face region survives: the uploaded pixels in each known face box lose their detail
    out = read_all(clips[0])
    first = round((rec["clip_t0"] - t0) * FPS)
    ratios = []
    for k in range(0, len(out), 2):
        for box in face_box(first + k):
            ref = cv2.cvtColor(frames[first + k], cv2.COLOR_RGB2BGR)
            ratios.append(sharpness(out[k], box) / sharpness(ref, box))
    assert len(ratios) >= 20 and max(ratios) < 0.25, f"worst face keeps {max(ratios):.2f} of its detail"
    bg = (slice(300, 350), slice(250, 400))  # away from both faces and bodies: the clip is still the scene
    ref0 = cv2.cvtColor(frames[first], cv2.COLOR_RGB2BGR)
    assert float(np.abs(out[0][bg].astype(int) - ref0[bg].astype(int)).mean()) < 6
