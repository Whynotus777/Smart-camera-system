"""End-to-end soak of the store box on real protocols (RTSP cameras from mediamtx, a MinIO bucket over the S3
API, the real record/clips/upload/status/retention roles and the fleet monitor), so throughput, latency, blur
and recovery are measured on the wire and not inferred from in-memory fakes.

The camera feed is the AVA face clips (blur_video_eval fetch) letterboxed into a 4K H.265 stream with the
source frame number drawn as a bit strip under the picture; every exported clip pulled back from the bucket is
decoded, each frame's number read from the strip, and every labeled face compared with the original pixels,
so a face that reached the bucket unblurred is counted. Events come from a scripted injector (no GPU here),
written into the event log exactly as the live role writes them. Faults: the store's uplink is black-holed
mid-upload, the RTSP server is killed and restarted, and the disk is pushed past the eviction threshold.

    python scripts/soak_store.py fetch-bins --dir data/soak-bin          # pinned mediamtx + MinIO
    python scripts/soak_store.py run --bins data/soak-bin                 # 1, 2, 4 cameras + faults (~35 min)
    python scripts/soak_store.py run --bins data/soak-bin --smoke         # 1 camera, 720p, ~3 min (CI)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from scs.app.source import FFMPEG, FFPROBE
from scs.contracts import Event, EventType
from scs.site import blur_video_eval
from scs.site.blur_eval import MIN_FACE_PX
from scs.site.config import StoreConfig
from scs.site.eventlog import EventLog
from scs.site.recorder import list_segments

REPO = Path(__file__).resolve().parents[1]
STORE_ZERO = REPO / "configs/stores/store-zero.yaml"
BINS = {  # name -> (url, sha256, member to extract)
    "mediamtx": (
        "https://github.com/bluenviron/mediamtx/releases/download/v1.22.1/mediamtx_v1.22.1_linux_amd64.tar.gz",
        "654fefeaefacec7af6b439ab918cddef24189111a50a6df23ee29aa0c0c31d13",
        "mediamtx",
    ),
    "minio": (
        "https://conda.anaconda.org/conda-forge/linux-64/minio-server-2025.10.15.17.29.55-ha770c72_1.conda",
        "4de06c59e37080837f9c6c3b40f1eac87c4b8dbf2f693b453de721bbe3354b72",
        "bin/minio",
    ),
}
BUCKET, CROP, KBPS_4K = "soak", 32, 6144
SMOKE_WAIT_S = 180.0  # s the smoke waits for its clip: it lands in 76-86 s on a good runner, so 90 s flaked
LEAK_CORR, UNTOUCHED_CORR = 0.75, 0.9  # above: not fully hidden; above: never pixelated at all


def fetch_bins(dest: Path) -> None:
    """Download and unpack the pinned binaries; MinIO ships as a conda package (zstd tars)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, sha, member) in BINS.items():
        if (dest / name).is_file():
            continue
        with urllib.request.urlopen(url, timeout=300) as r:  # noqa: S310 (pinned https URLs)
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise OSError(f"{url} does not match its pinned sha256")
        if url.endswith(".tar.gz"):
            raw = tarfile.open(fileobj=io.BytesIO(data)).extractfile(member)
        else:
            pkg = next(n for n in zipfile.ZipFile(io.BytesIO(data)).namelist() if n.startswith("pkg-"))
            tar = subprocess.run(
                ["zstd", "-dc"],  # noqa: S607
                input=zipfile.ZipFile(io.BytesIO(data)).read(pkg),
                capture_output=True,
                check=True,
            ).stdout
            raw = tarfile.open(fileobj=io.BytesIO(tar)).extractfile(member)
        assert raw is not None
        (dest / name).write_bytes(raw.read())
        (dest / name).chmod(0o755)


# ---- the camera feed -----


@dataclass
class Source:
    path: Path
    faces: list[list[list[int]]]  # per source frame: labeled faces (x, y, w, h) in feed pixels
    crops: dict[int, list[np.ndarray | None]]  # per source frame: CROP x CROP gray crops of each labeled face
    strip: tuple[int, int, int]  # (y0 of the bit strip, cell width, bits)


def _crop(gray: np.ndarray, box: list[int]) -> np.ndarray | None:
    x, y, w, h = box
    roi = gray[max(0, y) : y + h, max(0, x) : x + w]
    return cv2.resize(roi, (CROP, CROP), interpolation=cv2.INTER_AREA) if roi.size else None


def build_source(out: Path, width: int, height: int) -> Source:
    """The AVA clips letterboxed above a frame-number strip, encoded as the store camera would (H.265, 15 fps,
    1 s GOP, no B-frames, 6 Mbps scaled by pixel count)."""
    strip_h, cell, bits = height // 15, width // 32, 12
    top = height - strip_h
    kbps = round(KBPS_4K * width * height / (3840 * 2160))
    path = out / f"feed_{width}x{height}.mp4"
    enc = subprocess.Popen(  # noqa: S603
        [
            FFMPEG,
            *"-v error -y -f rawvideo -pix_fmt bgr24 -s".split(),
            f"{width}x{height}",
            *"-r 15 -i - -c:v libx265 -preset ultrafast -pix_fmt yuv420p".split(),
            "-x265-params",
            "keyint=15:min-keyint=15:bframes=0:log-level=error",
            "-b:v",
            f"{kbps}k",
            "-maxrate",
            f"{kbps}k",
            "-bufsize",
            f"{2 * kbps}k",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert enc.stdin is not None
    faces: list[list[list[int]]] = []
    crops: dict[int, list[np.ndarray | None]] = {}
    for clip in blur_video_eval.load():
        cap = cv2.VideoCapture(str(clip.path))
        for labels in clip.faces:
            ok, img = cap.read()
            if not ok:
                break
            s = min(width / img.shape[1], top / img.shape[0])
            small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            x0, y0 = (width - small.shape[1]) // 2, (top - small.shape[0]) // 2
            frame = np.zeros((height, width, 3), np.uint8)
            frame[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small
            idx = len(faces)
            for b in range(bits):
                if idx >> b & 1:
                    frame[
                        top + strip_h // 4 : height - strip_h // 4,
                        b * cell + cell // 4 : (b + 1) * cell - cell // 4,
                    ] = 255
            boxes = [
                [round(x * s) + x0, round(y * s) + y0, round(w * s), round(h * s)] for x, y, w, h in labels
            ]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces.append(boxes)
            crops[idx] = [_crop(gray, b) for b in boxes]
            enc.stdin.write(frame.tobytes())
        cap.release()
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("feed encode failed")
    return Source(path, faces, crops, (top, cell, bits))


def frame_number(frame: np.ndarray, src: Source) -> int | None:
    top, cell, bits = src.strip
    row = cv2.cvtColor(
        frame[top + (frame.shape[0] - top) // 2 : top + (frame.shape[0] - top) // 2 + 1], cv2.COLOR_BGR2GRAY
    )[0]
    idx = sum(1 << b for b in range(bits) if row[b * cell + cell // 2] > 128)
    return idx if idx < len(src.faces) else None


def detail_corr(now: np.ndarray, orig: np.ndarray) -> float:
    """Correlation of a face crop's detail finer than an 8-cell mosaic with the original's: an untouched face
    after two lossy encodes stays above 0.96, a pixelated one stays under 0.5 (measured on the AVA clips)."""

    def detail(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64)
        coarse = cv2.resize(x, (8, 8), interpolation=cv2.INTER_AREA)
        return x - cv2.resize(coarse, (CROP, CROP), interpolation=cv2.INTER_LINEAR)

    a, b = detail(now), detail(orig)
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


# ---- the store's uplink -----


class Uplink:
    """TCP relay in front of MinIO with a bandwidth cap; `cut` black-holes it (bytes stop, sockets stay open),
    as a dead WAN link does, and `restore` lets traffic through again."""

    def __init__(self, target: int, rate_bps: float):
        self.target, self.rate = target, rate_bps
        self.open = threading.Event()
        self.open.set()
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            client, _ = self.sock.accept()
            try:
                server = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                client.close()
                continue
            threading.Thread(target=self._pump, args=(client, server, self.rate), daemon=True).start()
            threading.Thread(target=self._pump, args=(server, client, 0), daemon=True).start()

    def _pump(self, a: socket.socket, b: socket.socket, rate: float) -> None:
        try:
            while data := a.recv(65536):
                self.open.wait()
                b.sendall(data)
                if rate:
                    time.sleep(len(data) / rate)
        except OSError:
            pass
        finally:
            for s in (a, b):
                s.close()

    def cut(self) -> None:
        self.open.clear()

    def restore(self) -> None:
        self.open.set()


# ---- processes -----


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Procs:
    def __init__(self, logs: Path):
        self.logs, self.live = logs, dict[str, subprocess.Popen]()
        logs.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, argv: list[str], env: dict[str, str] | None = None) -> subprocess.Popen:
        log = (self.logs / f"{name}.log").open("a")
        p = subprocess.Popen(  # noqa: S603
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env={**os.environ, **(env or {})},
            start_new_session=True,
        )
        self.live[name] = p
        return p

    def stop(self, *names: str) -> None:
        for n in names or list(self.live):
            if (p := self.live.pop(n, None)) and p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def cpu_s(pid: int) -> float:
    """CPU seconds of a process, its reaped children, and its live children (recursively)."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return 0.0
    own = sum(int(v) for v in f[11:15]) / os.sysconf("SC_CLK_TCK")
    return own + sum(cpu_s(c) for c in children(pid))


def children(pid: int) -> list[int]:
    try:
        return [
            int(c) for t in Path(f"/proc/{pid}/task").iterdir() for c in (t / "children").read_text().split()
        ]
    except OSError:
        return []


def recorder_cpu(record_pid: int) -> dict[str, float]:
    """Per camera: CPU seconds of the recorder's ffmpeg for it (by camera id in its argv)."""
    out = {}
    for c in children(record_pid):
        argv = Path(f"/proc/{c}/cmdline").read_bytes().split(b"\0")
        if (seg := next((a for a in argv if a.endswith(b".ts")), None)) is not None:
            out[Path(seg.decode()).parent.name] = cpu_s(c)
    return out


# ---- one soak -----


@dataclass
class Rig:
    bins: Path
    out: Path
    src: Source
    procs: Procs
    minio_port: int
    uplink: Uplink
    rtsp_port: int
    creds: dict[str, str]
    s3: Any = None
    n_cams: int = 0

    def start_cameras(self, n: int) -> None:
        conf = self.out / "mediamtx.yml"
        conf.write_text(
            yaml.safe_dump(
                {
                    "rtspAddress": f":{self.rtsp_port}",
                    "rtspTransports": ["tcp"],
                    "rtmp": False,
                    "hls": False,
                    "webrtc": False,
                    "srt": False,
                    "logLevel": "warn",
                    "paths": {"all_others": {}},
                }
            )
        )
        self.procs.start("mediamtx", [str(self.bins / "mediamtx"), str(conf)])
        time.sleep(1.5)
        for i in range(n):  # no -ss: a seek into a copied loop breaks -re pacing (cameras ran fast)
            self.procs.start(
                f"cam{i + 1:02d}",
                [
                    FFMPEG,
                    *"-v error -re -stream_loop -1".split(),
                    "-i",
                    str(self.src.path),
                    *"-c copy -f rtsp -rtsp_transport tcp".split(),
                    f"rtsp://127.0.0.1:{self.rtsp_port}/cam{i + 1:02d}",
                ],
            )
        self.n_cams = n

    def stop_cameras(self) -> None:
        self.procs.stop("mediamtx", *(f"cam{i + 1:02d}" for i in range(self.n_cams)))


def store_config(
    rig: Rig, name: str, n: int, segment_s: int, disk_high: float
) -> tuple[Path, StoreConfig, dict[str, str]]:
    raw = yaml.safe_load(STORE_ZERO.read_text())
    cams = raw["cameras"][:n]
    for c in cams:
        c.update(onvif_host=None, analytics=False, pose=False, record=True)
    raw.update(data_root=str(rig.out / name), cameras=cams)
    raw["recording"]["segment_s"] = segment_s
    raw["retention"].update(sweep_s=15, disk_high_pct=disk_high, disk_low_pct=disk_high - 1)
    raw["upload"] = {
        "backend": "s3",
        "target": BUCKET,
        "prefix": name,
        "part_mb": 5,
        "poll_s": 5,
        "endpoint_url": f"http://127.0.0.1:{rig.uplink.port}",
    }
    raw["dashboard"]["port"] = free_port()
    path = rig.out / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    env = {
        **rig.creds,
        **{c["rtsp_main_env"]: f"rtsp://127.0.0.1:{rig.rtsp_port}/{c['camera_id']}" for c in cams},
    }
    return path, StoreConfig.load(path), env


@dataclass
class Run:
    name: str
    cfg: StoreConfig
    t0: float
    events: dict[str, Event] = field(default_factory=dict)
    objects: dict[str, float] = field(default_factory=dict)  # key -> LastModified epoch
    status: list[dict] = field(default_factory=list)
    marks: dict[str, Any] = field(default_factory=dict)


def inject(run: Run, stop: threading.Event, every_s: float) -> None:
    """One shelf-interaction event per camera every `every_s`, staggered, with the live role's clip window."""
    log = EventLog(run.cfg.store_dir / "db" / "events.sqlite")
    ia, k = run.cfg.interaction, 0
    cams = run.cfg.cameras
    while not stop.wait(every_s / len(cams)):
        cam = cams[k % len(cams)]
        now = time.time()
        zone = next(z for z in cam.zones if z.type.value == "shelf")
        e = Event(
            event_id=f"{run.name}{k:05d}",
            type=EventType.SHELF_INTERACTION,
            camera_id=cam.camera_id,
            ts=now - 1,
            zone_id=zone.id,
            track_id=k,
            confidence=0.9,
            source="soak",
            data={"kind": "pickup_candidate", "t_end": now, "hands": ["right"]},
        )
        log.add([e], {e.event_id: (now - 1 - ia.pre_roll_s, now + ia.post_roll_s)})
        run.events[e.event_id] = e
        k += 1


def watch(rig: Rig, run: Run, stop: threading.Event) -> None:
    """Bucket listing (straight to MinIO, not through the store uplink) and /api/status, every 2 s."""
    url = f"http://127.0.0.1:{run.cfg.dashboard.port}/api/status"
    while not stop.wait(2):
        for page in rig.s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{run.name}/"):
            for o in page.get("Contents", []):
                run.objects.setdefault(o["Key"], o["LastModified"].timestamp())
        try:
            s = json.load(urllib.request.urlopen(url, timeout=5))  # noqa: S310 (local status page)
            run.status.append(
                {
                    "ts": time.time(),
                    "healthy": s["healthy"],
                    "alerts": s["alerts"],
                    "upload": s["upload"].get("problem"),
                }
            )
        except OSError:
            run.status.append({"ts": time.time(), "unreachable": True})


ROLES = ("record", "clips", "upload", "status", "retention")


def soak(
    rig: Rig,
    name: str,
    n: int,
    seconds: float,
    segment_s: int,
    every_s: float,
    faults: Callable[[Rig, Run, float], None] | None = None,
    wait_s: float = 0.0,
) -> dict:
    """Run the store roles for `seconds` against n cameras; returns the measurements."""
    disk_high = round(disk_pct(rig.out) + 3, 1)
    path, cfg, env = store_config(rig, name, n, segment_s, disk_high)
    fleet = rig.out / f"{name}-fleet.yaml"
    fleet.write_text(
        yaml.safe_dump(
            {
                "stores": [{"store_id": cfg.site_id, "url": f"http://127.0.0.1:{cfg.dashboard.port}"}],
                "down_after_s": 20,
                "poll_s": 5,
                "disk_max_pct": disk_high,
                "state_path": str(rig.out / f"{name}-fleet/state.json"),
                "alert_log": str(rig.out / f"{name}-fleet/alerts.jsonl"),
            }
        )
    )
    rig.start_cameras(n)
    run = Run(name, cfg, time.time())
    for role in ROLES:
        rig.procs.start(f"{name}-{role}", [sys.executable, "-m", "scs.site", "run", role, str(path)], env)
    rig.procs.start(f"{name}-fleet", [sys.executable, "-m", "scs.site", "fleet", str(fleet)])
    stop = threading.Event()
    for target, args in ((inject, (run, stop, every_s)), (watch, (rig, run, stop))):
        threading.Thread(target=target, args=args, daemon=True).start()
    time.sleep(5)
    roles = {r: rig.procs.live[f"{name}-{r}"].pid for r in ROLES}
    cpu0, rec0, w0 = {r: cpu_s(p) for r, p in roles.items()}, recorder_cpu(roles["record"]), time.time()
    if faults:
        faults(rig, run, seconds)
    else:
        time.sleep(seconds)
        if wait_s:  # a slow runner may still be exporting the first clip: wait for it, up to wait_s more
            end = time.time() + wait_s
            while time.time() < end and not any(
                o["Key"].endswith(".mp4")
                for page in rig.s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{name}/")
                for o in page.get("Contents", [])
            ):
                time.sleep(2)
    cpu1, rec1, wall = (
        {r: cpu_s(p) for r, p in roles.items()},
        recorder_cpu(roles["record"]),
        time.time() - w0,
    )
    stop.set()
    for r in ROLES:
        rig.procs.stop(f"{name}-{r}")
    rig.procs.stop(f"{name}-fleet")
    rig.stop_cameras()
    time.sleep(3)
    watch_once(rig, run)
    res = measure(rig, run, cpu0, cpu1, rec0, rec1, wall)
    res["fleet_alerts"] = (
        [json.loads(line) for line in (rig.out / f"{name}-fleet/alerts.jsonl").read_text().splitlines()]
        if (rig.out / f"{name}-fleet/alerts.jsonl").is_file()
        else []
    )
    return res


def watch_once(rig: Rig, run: Run) -> None:
    for page in rig.s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{run.name}/"):
        for o in page.get("Contents", []):
            run.objects.setdefault(o["Key"], o["LastModified"].timestamp())


def disk_pct(path: Path) -> float:
    """Used share the way status and retention see it (root-reserved blocks count as free)."""
    u = shutil.disk_usage(path)
    return 100 * u.used / u.total


# ---- faults -----


def first(run: Run, after: float, pred, timeout: float = 600) -> float | None:  # noqa: ANN001
    """Seconds after `after` until a status sample satisfies `pred`, or None."""
    end = time.time() + timeout
    seen = 0
    while time.time() < end:
        for s in run.status[seen:]:
            if s["ts"] >= after and not s.get("unreachable") and pred(s):
                return round(s["ts"] - after, 1)
        seen = len(run.status)
        time.sleep(1)
    return None


def alert(key: str):  # noqa: ANN201
    return lambda s: any(a["key"].startswith(key) for a in s["alerts"])


def no_alert(key: str):  # noqa: ANN201
    return lambda s: not any(a["key"].startswith(key) for a in s["alerts"])


def inject_faults(rig: Rig, run: Run, seconds: float) -> None:
    f = run.marks
    end = time.time() + seconds
    time.sleep(110)  # first clips are exported and uploading
    # 1. uplink black-holed while a multipart upload is half done
    s3, key, upload_id = rig.s3, None, None
    deadline = time.time() + 400  # 4K clips land ~3-4 min after their event
    root = run.cfg.store_dir
    while time.time() < deadline and key is None:  # MinIO lists multipart uploads by exact key only
        for clip in root.glob("clips/*/[!.]*.mp4"):
            k = f"{run.name}/{run.cfg.site_id}/{clip.relative_to(root).as_posix()}"
            for u in s3.list_multipart_uploads(Bucket=BUCKET, Prefix=k).get("Uploads", []):
                if s3.list_parts(Bucket=BUCKET, Key=k, UploadId=u["UploadId"]).get("Parts"):
                    key, upload_id = k, u["UploadId"]
        time.sleep(0.1)
    if key:
        parts = s3.list_parts(Bucket=BUCKET, Key=key, UploadId=upload_id)["Parts"]
        rig.uplink.cut()
        f["net_cut"] = time.time()
        f["net_alert_s"] = first(run, f["net_cut"], alert("upload"), 240)
        time.sleep(max(0, 90 - (time.time() - f["net_cut"])))
        rig.uplink.restore()
        f["net_restored"] = time.time()
        while key not in run.objects and time.time() < f["net_restored"] + 600:
            time.sleep(1)
        f["net_key_done_s"] = round(run.objects[key] - f["net_restored"], 1) if key in run.objects else None
        ids = {u["UploadId"] for u in s3.list_multipart_uploads(Bucket=BUCKET, Prefix=key).get("Uploads", [])}
        f["net_parts_before_cut"] = len(parts)
        f["net_resumed_same_upload"] = key in run.objects and upload_id not in ids and not ids
        f["net_etag"] = s3.head_object(Bucket=BUCKET, Key=key)["ETag"] if key in run.objects else None
        f["net_clear_s"] = first(run, f["net_restored"], no_alert("upload"), 600)
        f["net_key"] = key
    # 2. RTSP server (all cameras) dies and comes back after 45 s
    rig.stop_cameras()
    f["rtsp_down"] = time.time()
    f["rtsp_alert_s"] = first(run, f["rtsp_down"], alert("camera:"), 120)
    time.sleep(max(0, 45 - (time.time() - f["rtsp_down"])))
    rig.start_cameras(rig.n_cams)
    f["rtsp_up"] = time.time()
    f["rtsp_recovered_s"] = first(run, f["rtsp_up"], no_alert("camera:"), 300)
    # 3. disk pushed past the eviction threshold for 60 s
    u = shutil.disk_usage(rig.out)
    ballast = rig.out / "ballast.bin"
    need = int((run.cfg.retention.disk_high_pct + 0.5) / 100 * u.total - u.used)
    try:
        with ballast.open("wb") as fh:
            os.posix_fallocate(fh.fileno(), 0, max(need, 1))
        f["disk_full"] = time.time()
        f["disk_ballast_gb"] = round(need / 1e9, 2)
        f["disk_alert_s"] = first(run, f["disk_full"], alert("disk"), 120)
        time.sleep(60)
        f["disk_evictions"] = retention_evictions(rig.procs.logs / f"{run.name}-retention.log")
    finally:
        ballast.unlink(missing_ok=True)
    f["disk_freed"] = time.time()
    f["disk_clear_s"] = first(run, f["disk_freed"], no_alert("disk"), 120)
    time.sleep(max(30, end - time.time()))


def inject_eviction(rig: Rig, run: Run, seconds: float) -> None:
    """Uplink down, clips pile up, the disk crosses the eviction line: loss must be ledgered and alerted."""
    f, root = run.marks, run.cfg.store_dir
    rig.uplink.cut()
    f["uplink_cut"] = time.time()
    end = time.time() + 240
    while time.time() < end and len(list(root.glob("clips/*/[!.]*.mp4"))) < 2:
        time.sleep(2)
    f["clips_waiting"] = len(list(root.glob("clips/*/[!.]*.mp4")))
    u = shutil.disk_usage(rig.out)
    ballast = rig.out / "ballast.bin"
    try:
        with ballast.open("wb") as fh:
            os.posix_fallocate(
                fh.fileno(), 0, int((run.cfg.retention.disk_high_pct + 0.5) / 100 * u.total - u.used)
            )
        f["ballast_on"] = time.time()
        f["evicted_alert_s"] = first(run, f["ballast_on"], alert("evicted"), 120)
        time.sleep(30)
    finally:
        ballast.unlink(missing_ok=True)
    rig.uplink.restore()
    time.sleep(90)  # what survived uploads
    ledger = root / "state/evicted.jsonl"
    rows = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.is_file() else []
    f["ledger"] = {k: sum(r["kind"] == k for r in rows) for k in {r["kind"] for r in rows}}
    wanted = {
        r["clip"] for m in root.glob("manifests/*.jsonl") for r in map(json.loads, m.read_text().splitlines())
    }
    gone = {r["path"] for r in rows}
    watch_once(rig, run)
    safe = {k.split("/", 2)[2] for k in run.objects} | {
        p.relative_to(root).as_posix() for p in root.glob("clips/*/*.mp4")
    }
    f["manifest_clips"] = len(wanted)
    f["silently_lost"] = sorted(wanted - safe - gone)


def retention_evictions(log: Path) -> int:
    n = 0
    for line in log.read_text().splitlines():
        if "evicted=" in line:
            n += int(line.split("evicted=")[1].split(")")[0].split(",")[0])
    return n


# ---- measurement -----


def segment_fps(cfg: StoreConfig, cam: str, since: float) -> tuple[float, float]:
    """(sustained, worst) fps over closed segments recorded after `since` (first and open ones skipped)."""
    segs = [s for s in list_segments(cfg.store_dir, cam, cfg.recording.segment_s) if s.t0 >= since][1:-1]
    rates, frames, span = [], 0, 0.0
    for s in segs:
        if not s.path.exists():
            continue
        out = subprocess.run(  # noqa: S603
            [
                FFPROBE,
                *"-v error -select_streams v:0 -count_packets -show_entries".split(),
                "stream=nb_read_packets",
                "-of",
                "csv=p=0",
                str(s.path),
            ],
            capture_output=True,
            text=True,
        )
        n = int((out.stdout.split() or ["0"])[0])  # MPEG-TS repeats the stream under its program
        rates.append(n / (s.t1 - s.t0))
        frames, span = frames + n, span + s.t1 - s.t0
    return (round(frames / span, 2), round(min(rates), 2)) if span else (0.0, 0.0)


def rescore(rig: Rig, run: Run) -> dict:
    """Pull every exported clip back from the bucket and score every labeled face."""
    faces = leaked = frames = unread = 0
    untouched: list[int] = []  # each untouched face's frame position in its clip
    worst, corrs = -1.0, []
    blurred = {
        r["clip"]: r.get("face_blurred")
        for k in run.objects
        if k.endswith(".jsonl")
        for r in map(json.loads, rig.s3.get_object(Bucket=BUCKET, Key=k)["Body"].read().splitlines())
    }
    clips = [k for k in run.objects if k.endswith(".mp4")]
    unvouched = [k for k in clips if not blurred.get(k.split("/", 2)[2])]
    tmp = rig.out / "rescore.mp4"
    for key in clips:
        rig.s3.download_file(BUCKET, key, str(tmp))
        cap = cv2.VideoCapture(str(tmp))
        pos = -1
        while True:
            pos += 1
            ok, img = cap.read()
            if not ok:
                break
            frames += 1
            if (idx := frame_number(img, rig.src)) is None:
                unread += 1
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for box, orig in zip(rig.src.faces[idx], rig.src.crops[idx], strict=False):
                if min(box[2], box[3]) < MIN_FACE_PX or orig is None or (now := _crop(gray, box)) is None:
                    continue
                corr = detail_corr(now, orig)
                corrs.append(corr)
                faces += 1
                leaked += corr > LEAK_CORR
                if corr > UNTOUCHED_CORR:
                    untouched.append(pos)
                worst = max(worst, corr)
        cap.release()
    tmp.unlink(missing_ok=True)
    hist = np.histogram(corrs, bins=[-1, 0.25, 0.5, 0.75, 0.9, 1.01])[0].tolist() if corrs else []
    return {
        "clips": len(clips),
        "frames": frames,
        "unread_frames": unread,
        "faces": faces,
        "leaked": leaked,
        "hidden": round(1 - leaked / faces, 4) if faces else None,
        "touched": round(1 - len(untouched) / faces, 4) if faces else None,
        "untouched_at": untouched[:40],
        "worst_corr": round(worst, 3),
        "corr_hist_0.25_0.5_0.75_0.9": hist,
        "unvouched_objects": unvouched,
    }


def measure(rig: Rig, run: Run, cpu0: dict, cpu1: dict, rec0: dict, rec1: dict, wall: float) -> dict:
    cfg = run.cfg
    cams = [c.camera_id for c in cfg.cameras]
    fps = {c: segment_fps(cfg, c, run.t0) for c in cams}
    lat = sorted(
        run.objects[k] - run.events[eid].data["t_end"]
        for k in run.objects
        if k.endswith(".mp4") and (eid := Path(k).stem.split("_", 1)[1]) in run.events
    )
    roles = {r: round((cpu1[r] - cpu0[r]) / wall, 3) for r in cpu0}
    rec = {c: round((rec1.get(c, 0) - rec0.get(c, 0)) / wall, 3) for c in cams}
    due = [
        e
        for e in run.events.values()
        if e.data["t_end"] + cfg.interaction.post_roll_s + cfg.recording.segment_s + 10 < run.t0 + wall
    ]
    return {
        "name": run.name,
        "cameras": len(cams),
        "wall_s": round(wall),
        "fps": fps,
        "recorder_cores": rec,
        "role_cores": roles,
        "store_cores_per_camera": round(sum(roles.values()) / len(cams), 3),
        "events": len(run.events),
        "events_due": len(due),
        "clips_in_bucket": len(lat),
        "latency_s": {
            "p50": round(float(np.percentile(lat, 50)), 1),
            "p95": round(float(np.percentile(lat, 95)), 1),
            "max": round(lat[-1], 1),
        }
        if lat
        else None,
        "blur": rescore(rig, run),
        "faults": {k: v for k, v in run.marks.items()},
        "status_samples": len(run.status),
    }


# ---- main -----


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-bins").add_argument("--dir", type=Path, default=REPO / "data/soak-bin")
    r = sub.add_parser("run")
    r.add_argument("--bins", type=Path, default=REPO / "data/soak-bin")
    r.add_argument("--out", type=Path, default=REPO / "data/soak")
    r.add_argument("--phases", default="1:360,2:360,4:360", help="cameras:seconds,...")
    r.add_argument("--fault-seconds", type=float, default=900, help="2-camera fault phase; 0 skips it")
    r.add_argument("--evict", action="store_true", help="only the eviction scenario (2 cameras, ~6 min)")
    r.add_argument("--every", type=float, default=30, help="seconds between events per camera")
    r.add_argument("--smoke", action="store_true", help="1 camera, 720p, 10 s segments, ~3 min, no faults")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a killed soak still stops its processes
    if a.cmd == "fetch-bins":
        fetch_bins(a.dir)
        return 0
    size, segment_s, phases, fault_s = (
        ((1280, 720), 10, "1:150", 0.0)
        if a.smoke
        else ((3840, 2160), StoreConfig.load(STORE_ZERO).recording.segment_s, a.phases, a.fault_seconds)
    )
    a.out.mkdir(parents=True, exist_ok=True)
    procs = Procs(a.out / "logs")
    try:
        src = build_source(a.out, *size)
        creds = {
            "AWS_ACCESS_KEY_ID": secrets.token_hex(8),
            "AWS_SECRET_ACCESS_KEY": secrets.token_hex(16),
            "AWS_DEFAULT_REGION": "us-east-1",
        }
        minio_port = free_port()
        procs.start(
            "minio",
            [
                str(a.bins / "minio"),
                "server",
                str(a.out / "minio"),
                "--address",
                f"127.0.0.1:{minio_port}",
                "--console-address",
                f"127.0.0.1:{free_port()}",
            ],
            {
                "MINIO_ROOT_USER": creds["AWS_ACCESS_KEY_ID"],
                "MINIO_ROOT_PASSWORD": creds["AWS_SECRET_ACCESS_KEY"],
            },
        )
        import boto3

        os.environ.update(creds)
        s3 = boto3.client("s3", endpoint_url=f"http://127.0.0.1:{minio_port}")
        for _ in range(60):
            try:
                s3.create_bucket(Bucket=BUCKET)
                break
            except Exception:  # noqa: BLE001 (MinIO still starting)
                time.sleep(0.5)
        rig = Rig(a.bins, a.out, src, procs, minio_port, Uplink(minio_port, 3e6), free_port(), creds, s3)
        results = []
        for spec in filter(None, phases.split(",")):
            n, secs = (int(v) for v in spec.split(":"))
            results.append(
                soak(
                    rig,
                    f"c{n}-{int(time.time())}",
                    n,
                    secs,
                    segment_s,
                    a.every,
                    wait_s=SMOKE_WAIT_S if a.smoke else 0.0,
                )
            )
            print(json.dumps(results[-1]), flush=True)
        if a.evict:
            results.append(
                soak(rig, f"evict-{int(time.time())}", 2, 0, segment_s, a.every, faults=inject_eviction)
            )
            print(json.dumps(results[-1]), flush=True)
        elif fault_s:
            results.append(
                soak(rig, f"faults-{int(time.time())}", 2, fault_s, segment_s, a.every, faults=inject_faults)
            )
            print(json.dumps(results[-1]), flush=True)
    finally:
        procs.stop()
    (a.out / "results.json").write_text(json.dumps(results, indent=1))
    floor = StoreConfig.load(STORE_ZERO).privacy.blur_min_video_recall_by_variant["clean"]
    bad = [
        r["name"]
        for r in results
        if r["faults"].get("silently_lost")
        or r["faults"].get("evicted_alert_s", 0) is None
        or (not r["name"].startswith("evict") and not r["clips_in_bucket"])
        or r["blur"]["unvouched_objects"]
        or (r["blur"]["touched"] or 0) < floor
    ]
    print("FAIL: " + ", ".join(bad) if bad else "PASS", flush=True)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
