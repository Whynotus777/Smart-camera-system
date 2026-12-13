"""Install-day commissioning: one command that checks a store end to end and writes a versioned JSON report;
exit 0 passes, 1 means a check failed, 2 refuses a store that is not set up to blur before anything leaves."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from scs.app.source import FFMPEG
from scs.contracts import CameraProfile
from scs.ingest.urls import redact_text, url_from_env
from scs.site import blur, blur_people, budget, clock, onboard, status
from scs.site.audit import surviving_faces
from scs.site.clips import default_blurrer
from scs.site.config import StoreCamera, StoreConfig, check

SCHEMA = "scs.commission/1"
RULES = Path(__file__).resolve().parents[3] / "deploy" / "store" / "alerts" / "store-zero.rules.yml"
FIGURE = Path(__file__).parent / "assets" / "selftest_figure.jpg"  # AI-generated, shipped with the code
FIGURE_SHA256 = "dba8750855ccb0bd4a3f7c72599d715a6e5633880c09abfbb6354f43e447d336"
MIN_SELFTEST_H = 720
MIN_DECODED = 15  # frames that must decode from each stream


@dataclass
class Result:
    id: str
    name: str
    status: str = "pass"  # pass | fail | skip
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Deps:
    """What the checks reach outside the process for, so tests can stand in for cameras, chrony and S3."""

    profile: Callable[[StoreConfig, StoreCamera], CameraProfile] = lambda cfg, cam: cfg.profile(cam)
    frame: Callable[[StoreCamera], np.ndarray] = lambda cam: onboard.grab_frame(
        url_from_env(cam.rtsp_main_env)
    )
    discover: Callable[[], list] = lambda: onboard.discover_onvif(2.0)
    clock: Callable[[StoreConfig], dict] = clock.measure
    s3: Callable[[StoreConfig], Any] = lambda cfg: _s3_client(cfg)
    promtool: str | None = shutil.which("promtool")
    seconds: float = 5.0


def _s3_client(cfg: StoreConfig) -> Any:
    import boto3

    return boto3.client("s3", endpoint_url=cfg.upload.endpoint_url)


def refusals(cfg: StoreConfig) -> list[str]:
    """Settings under which this store would let unblurred faces leave the box: commissioning refuses them."""
    p = cfg.privacy
    return ([] if p.blur_faces_on_export else ["privacy.blur_faces_on_export is off"]) + (
        [] if p.blur_people == "dfine" else ["privacy.blur_people is off (the head fallback is mandatory)"]
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decoded_frames(url: str, n: int = MIN_DECODED, timeout_s: float = 30.0) -> int:
    """Frames ffmpeg actually decodes from the stream's first n."""
    r = subprocess.run(  # noqa: S603
        [
            FFMPEG,
            "-v",
            "error",
            "-nostdin",
            "-stats",
            *onboard._opts(url),
            "-i",
            url,  # noqa: S603
            *f"-map 0:v:0 -frames:v {n} -f null -".split(),
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    found = re.findall(r"frame=\s*(\d+)", r.stderr)
    return int(found[-1]) if found else 0


def config_and_secrets(cfg: StoreConfig, deps: Deps) -> Result:
    issues = check(cfg)  # env var *names* and paths only, never a value
    if cfg.upload.backend == "s3":
        try:
            import boto3

            if boto3.Session().get_credentials() is None:
                issues.append("upload.backend is s3 but no AWS credentials are available")
        except ImportError:
            issues.append("upload.backend is s3 but boto3 is not installed")
    return Result(
        "config",
        "config and secrets",
        "fail" if issues else "pass",
        "; ".join(issues) or f"{len(cfg.cameras)} cameras, every secret present",
        {"issues": issues},
    )


def one_camera(cfg: StoreConfig, cam: StoreCamera, deps: Deps) -> dict[str, Any]:
    h = onboard.check_camera(cam, deps.profile(cfg, cam), deps.seconds)
    row: dict[str, Any] = {
        "camera": cam.camera_id,
        "problems": list(h.problems),
        "width": h.width,
        "height": h.height,
        "fps": h.fps and round(h.fps, 2),
    }
    if not h.problems:
        try:
            got = decoded_frames(url_from_env(cam.rtsp_main_env))
            row["decoded_frames"] = got
            if got < MIN_DECODED:
                row["problems"].append(f"only {got} of {MIN_DECODED} frames decoded")
        except Exception as ex:  # noqa: BLE001
            row["problems"].append(redact_text(str(ex))[:200])
    if cam.onvif_host and clock.camera_drift(cam.onvif_host) is None:
        row["problems"].append(f"ONVIF at {cam.onvif_host} did not answer")
    return row


def cameras(cfg: StoreConfig, deps: Deps) -> Result:
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda c: one_camera(cfg, c, deps), cfg.cameras))
    found = [f.host for f in deps.discover()]
    bad = [f"{r['camera']}: {'; '.join(r['problems'])}" for r in rows if r["problems"]]
    return Result(
        "cameras",
        "cameras",
        "fail" if bad else "pass",
        "; ".join(bad) or f"{len(rows)} streams decode at the expected size and rate",
        {"cameras": rows, "onvif_discovered": found},
    )


def clock_sync(cfg: StoreConfig, deps: Deps) -> Result:
    c = deps.clock(cfg)
    problems = clock.issues(c)
    if c["ntp_synced"] is None and c["ntp_offset_s"] is None:
        problems.append("box clock sync unknown: chronyc did not answer")
    return Result(
        "clock",
        "clock sync",
        "fail" if problems else "pass",
        "; ".join(problems) or f"NTP offset {c['ntp_offset_s']:+.3f} s, cameras within tolerance",
        c,
    )


def disk(cfg: StoreConfig, deps: Deps) -> Result:
    root = cfg.store_dir
    while not root.exists():
        root = root.parent
    total, used, free = shutil.disk_usage(root)
    need_gb = budget.estimate(cfg).disk_tb_for_retention * 1024
    usable_gb = total * cfg.retention.disk_low_pct / 100 / 1e9 - used / 1e9
    data = {
        "path": str(root),
        "total_gb": round(total / 1e9, 1),
        "free_gb": round(free / 1e9, 1),
        "used_pct": round(100 * used / total, 1),
        "need_gb": round(need_gb, 1),
        "usable_gb": round(usable_gb, 1),
    }
    ok = usable_gb >= need_gb
    return Result(
        "disk",
        "disk and retention headroom",
        "pass" if ok else "fail",
        f"{usable_gb:.0f} GB usable below the {cfg.retention.disk_low_pct:.0f}% mark, "
        f"{cfg.retention.segments_hours:g} h of footage needs {need_gb:.0f} GB",
        data,
    )


def models(cfg: StoreConfig, deps: Deps) -> Result:
    want = {
        "face": (blur.MODEL_PATH, blur.MODEL_SHA256),
        "person": (blur_people.PERSON_MODEL, blur_people.PERSON_SHA256),
    }
    problems, data = [], {}
    for name, (path, pin) in want.items():
        if not path.is_file():
            problems.append(f"{name} model missing at {path}")
        elif (got := sha256(path)) != pin:
            problems.append(f"{name} model hash {got[:12]} does not match the pinned {pin[:12]}")
        data[name] = str(path)
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        problems.append("onnxruntime is not installed")
    return Result(
        "models",
        "model files and hashes",
        "fail" if problems else "pass",
        "; ".join(problems) or "face and person models match their pinned sha256",
        data,
    )


def draw_head(img: np.ndarray, cx: int, cy: int, r: int) -> blur.Box:
    """A generated frontal head (not a real person) on the frame; returns its box."""
    import cv2

    pad = r // 2  # a plain grey panel behind the head, so a busy scene cannot hide the generated face
    cv2.rectangle(img, (cx - r - pad, cy - 2 * r), (cx + r + pad, cy + 2 * r), (110, 110, 110), -1)
    cv2.ellipse(img, (cx, cy), (r, int(r * 1.25)), 0, 0, 360, (150, 175, 225), -1)
    cv2.ellipse(img, (cx, cy - int(r * 0.9)), (r, int(r * 0.5)), 0, 180, 360, (25, 30, 45), -1)
    for dx in (-0.4, 0.4):
        cv2.ellipse(
            img,
            (cx + int(dx * r), cy - int(r * 0.15)),
            (max(1, r // 5), max(1, r // 9)),
            0,
            0,
            360,
            (240, 240, 240),
            -1,
        )
        cv2.circle(img, (cx + int(dx * r), cy - int(r * 0.15)), max(1, r // 14), (25, 20, 20), -1)
    cv2.line(img, (cx, cy), (cx, cy + int(r * 0.3)), (100, 125, 160), max(1, r // 12))
    cv2.ellipse(
        img, (cx, cy + int(r * 0.6)), (r // 3, max(1, r // 10)), 0, 0, 180, (60, 60, 170), max(1, r // 10)
    )
    return cx - r, cy - int(r * 1.25), 2 * r, int(2.5 * r)


def mosaic(img: np.ndarray, box: blur.Box) -> float:
    """Share of the box's pixels equal to their right neighbour: ~0 in a photo, ~1 once pixelated."""
    x, y, w, h = box
    r = img[max(y, 0) : y + h, max(x, 0) : x + w]
    return float((r[:, 1:] == r[:, :-1]).all(axis=2).mean())


def broken_detector(_: np.ndarray) -> list[blur.Box]:
    raise RuntimeError("commission: simulated detector failure")


def blur_selftest(cfg: StoreConfig, deps: Deps) -> Result:
    """A generated head on a live frame goes through the production blurrer: it must be pixelated, a person
    detector run must work, and a detector that raises must blank the frame. Nothing is stored or uploaded."""
    import cv2

    frame = deps.frame(cfg.cameras[0])
    if frame.shape[0] < MIN_SELFTEST_H:  # a head must be big enough to detect; real cameras are 1080p or more
        scale = MIN_SELFTEST_H / frame.shape[0]
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    frame = frame.copy()
    h, w = frame.shape[:2]
    r = max(24, h // 12)
    head = draw_head(frame, w // 2, h // 2, r)
    blurrer = default_blurrer(cfg)
    out = blurrer(frame.copy())
    persons = (
        len(blurrer.people(frame)) if blurrer.people else 0
    )  # the person model must run, whatever it sees
    covered = np.zeros((h, w), np.uint8)
    for (x, y, bw, bh), _ in blurrer.active:
        covered[max(y, 0) : y + bh, max(x, 0) : x + bw] = 1
    x, y, bw, bh = head
    share = float(covered[max(y, 0) : y + bh, max(x, 0) : x + bw].mean())
    closed = blur.FaceBlurrer(broken_detector)(frame.copy())
    problems = []
    hx, hy, hw, hh = head
    changed = float(
        (out[max(hy, 0) : hy + hh, max(hx, 0) : hx + hw] != frame[max(hy, 0) : hy + hh, max(hx, 0) : hx + hw])
        .any(axis=2)
        .mean()
    )
    if share < 0.8 or changed < 0.03:
        problems.append(f"the generated head was not pixelated (covered {share:.2f}, changed {changed:.2f})")
    if mosaic(closed, (0, 0, w, h)) < 0.8:
        problems.append("a failing detector did not blank the frame")
    p = cfg.privacy
    regions = [
        (x0, y0, x1 - x0, y1 - y0)
        for x0, y0, x1, y1 in map(lambda a: blur.padded(a[0], blur.PAD, out.shape), blurrer.active)
    ]
    if left := surviving_faces(out, regions, p.audit_conf):
        problems.append(f"the audit found {len(left)} face(s) outside the pixelated regions")
    pinned = FIGURE.is_file() and sha256(FIGURE) == FIGURE_SHA256  # a generated person; YuNet scores it ~0.9
    fig = cv2.imread(str(FIGURE)) if pinned else None
    if fig is None:
        problems.append(f"the self-test figure {FIGURE.name} is missing or does not match its pinned sha256")
    else:
        fh = h // 2
        fig = cv2.resize(fig, (int(fig.shape[1] * fh / fig.shape[0]), fh))
        broken = frame.copy()  # the same frame as a blurrer that does nothing would leave it
        broken[:fh, : fig.shape[1]] = fig[:, :w]
        if not surviving_faces(broken, (), p.audit_conf):
            problems.append(
                "the audit did not catch the generated face on the unblurred frame (broken blurrer)"
            )
        b2 = default_blurrer(cfg)
        fixed = b2(broken.copy())
        regs = [
            (x0, y0, x1 - x0, y1 - y0)
            for x0, y0, x1, y1 in map(lambda a: blur.padded(a[0], blur.PAD, fixed.shape), b2.active)
        ]
        if surviving_faces(fixed, regs, p.audit_conf):
            problems.append("the audit found a face outside the pixelated regions of the blurred figure")
    return Result(
        "blur",
        "blur self-test",
        "fail" if problems else "pass",
        "; ".join(problems)
        or f"head pixelated (covered {share:.2f}); fail-closed verified; audit clean, broken blurrer caught",
        {"covered": round(share, 2), "persons_seen": persons},
    )


def upload_path(cfg: StoreConfig, deps: Deps) -> Result:
    if cfg.upload.backend != "s3":
        return Result(
            "upload", "upload path", "skip", f"upload.backend is {cfg.upload.backend}: no S3 to test"
        )
    key = f"{cfg.upload.prefix}{cfg.site_id}/.commission/{uuid.uuid4().hex}"
    try:
        s3 = deps.s3(cfg)
        s3.put_object(Bucket=cfg.upload.target, Key=key, Body=b"commission")
        s3.delete_object(Bucket=cfg.upload.target, Key=key)
    except Exception as ex:  # noqa: BLE001
        return Result(
            "upload", "upload path", "fail", f"put/delete on a test key failed: {type(ex).__name__}: {ex}"
        )
    return Result("upload", "upload path", "pass", "put and delete on a test key succeeded", {"key": key})


def metrics_scrape(cfg: StoreConfig, deps: Deps) -> Result:
    stop = threading.Event()
    srv = status.serve(cfg, stop, port=0)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/metrics", timeout=10) as r:  # noqa: S310
            body, code = r.read().decode(), r.status
    except OSError as ex:
        return Result("metrics", "/metrics scrape", "fail", f"{type(ex).__name__}: {ex}")
    finally:
        stop.set()
    ok = code == 200 and "scs_store_healthy" in body
    return Result(
        "metrics",
        "/metrics scrape",
        "pass" if ok else "fail",
        f"{body.count(chr(10))} lines" if ok else f"HTTP {code}, scs_store_healthy missing",
    )


def alert_rules(cfg: StoreConfig, deps: Deps) -> Result:
    if not deps.promtool or not RULES.is_file():
        return Result("rules", "alert rules", "skip", "promtool or the rules file is not on this box")
    r = subprocess.run([deps.promtool, "check", "rules", str(RULES)], capture_output=True, text=True)  # noqa: S603
    return Result(
        "rules",
        "alert rules",
        "pass" if r.returncode == 0 else "fail",
        (r.stdout or r.stderr).strip().splitlines()[-1][:200],
    )


CHECKS = (
    config_and_secrets,
    cameras,
    clock_sync,
    disk,
    models,
    blur_selftest,
    upload_path,
    metrics_scrape,
    alert_rules,
)


def run_checks(cfg: StoreConfig, deps: Deps) -> list[Result]:
    out = []
    for fn in CHECKS:
        try:
            out.append(fn(cfg, deps))
        except Exception as ex:  # noqa: BLE001 (a crashing check is a failed check, never a skipped one)
            out.append(
                Result(
                    fn.__name__,
                    fn.__name__.replace("_", " "),
                    "fail",
                    redact_text(f"{type(ex).__name__}: {ex}")[:300],
                )
            )
    return out


def report(cfg: StoreConfig, results: list[Result], verdict: str, started: float) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "site_id": cfg.site_id,
        "started": started,
        "finished": time.time(),
        "verdict": verdict,
        "checks": [asdict(r) for r in results],
    }


def summary(rep: dict[str, Any], path: Path | None) -> str:
    mark = {"pass": "PASS", "fail": "FAIL", "skip": "skip"}
    lines = [f"{mark[c['status']]}  {c['name']:30} {c['detail']}" for c in rep["checks"]]
    n = {s: sum(c["status"] == s for c in rep["checks"]) for s in mark}
    lines.append(
        f"COMMISSION {rep['verdict'].upper()}: {n['pass']} passed, {n['fail']} failed, {n['skip']} skipped"
        + (f"; report {path}" if path else "")
    )
    return "\n".join(lines)


def commission(cfg: StoreConfig, deps: Deps | None = None) -> tuple[int, dict[str, Any], Path | None]:
    """Run every check; (exit code, report, path of the written report)."""
    started = time.time()
    if reasons := refusals(cfg):
        rep = report(cfg, [Result("refused", "refused", "fail", "; ".join(reasons))], "refused", started)
        return 2, rep, None
    results = run_checks(cfg, deps or Deps())
    verdict = "fail" if any(r.status == "fail" for r in results) else "pass"
    rep = report(cfg, results, verdict, started)
    path = (
        cfg.store_dir
        / "commission"
        / f"commission-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(started))}.json"
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rep, indent=1))
    except OSError:
        return (0 if verdict == "pass" else 1), rep, None
    return (0 if verdict == "pass" else 1), rep, path
