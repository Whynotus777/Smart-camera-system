"""Camera onboarding: finds cameras on the LAN, verifies each stream against the profile the GPU budget
assumes, and previews zones on a still, so problems surface at install time instead of in the data.

Discovery is ONVIF WS-Discovery plus an RTSP port scan for cameras that don't answer it. Stream
checks and stills shell out to ffprobe/ffmpeg (already required by the recorder), so onboarding
adds no dependency, and every URL is redacted before it is printed.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET  # noqa: S405 (replies to our own LAN probe)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from scs.app.source import FFMPEG, FFPROBE
from scs.contracts import CameraProfile
from scs.geometry import to_pixels
from scs.ingest.urls import redact_text, url_from_env
from scs.site.config import StoreCamera, StoreConfig

WSD_ADDR = ("239.255.255.250", 3702)
CODECS = {"h264": "h264", "hevc": "h265", "mjpeg": "mjpeg"}  # ffprobe name -> contracts.Codec
_PROBE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
 xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
<e:Header><w:MessageID>uuid:{mid}</w:MessageID><w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>
<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>"""


@dataclass(frozen=True)
class Found:
    host: str
    xaddrs: tuple[str, ...] = ()
    name: str | None = None
    hardware: str | None = None


def parse_probe_match(xml: bytes | str, host: str) -> Found | None:
    """One WS-Discovery ProbeMatch reply -> Found (ONVIF device service URLs, name and hardware scopes)."""
    try:
        root = ET.fromstring(xml)  # noqa: S314
    except ET.ParseError:
        return None
    text = {el.tag.rsplit("}", 1)[-1]: (el.text or "") for el in root.iter()}
    if "XAddrs" not in text:
        return None
    scopes = text.get("Scopes", "").split()

    def scope(kind: str) -> str | None:
        vals = [s.rsplit("/", 1)[-1].replace("%20", " ") for s in scopes if f"onvif.org/{kind}/" in s]
        return vals[0] if vals else None

    return Found(host, tuple(text["XAddrs"].split()), scope("name"), scope("hardware"))


def discover_onvif(timeout_s: float = 3.0) -> list[Found]:
    """Multicast one ONVIF Probe and collect replies for `timeout_s` seconds."""
    found: dict[str, Found] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as sock:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.settimeout(0.5)
        sock.sendto(_PROBE.format(mid=uuid.uuid4()).encode(), WSD_ADDR)
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            try:
                data, (host, _) = sock.recvfrom(65535)
            except TimeoutError:
                continue
            if (f := parse_probe_match(data, host)) is not None:
                found[host] = f
    return sorted(found.values(), key=lambda f: ipaddress.ip_address(f.host))


def scan_rtsp(cidr: str, port: int = 554, timeout_s: float = 0.4) -> list[str]:
    """Hosts in `cidr` with an open RTSP port: finds cameras that don't answer WS-Discovery."""
    hosts = [str(h) for h in ipaddress.ip_network(cidr, strict=False).hosts()]

    def is_open(h: str) -> bool:
        with socket.socket() as s:
            s.settimeout(timeout_s)
            return s.connect_ex((h, port)) == 0

    with ThreadPoolExecutor(64) as ex:
        return [h for h, ok in zip(hosts, ex.map(is_open, hosts), strict=True) if ok]


@dataclass
class StreamHealth:
    camera_id: str
    ok: bool = False
    codec: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None  # measured from packet timestamps
    keyframe_s: float | None = None  # mean keyframe interval
    first_frame_s: float | None = None  # connect -> first decoded frame (what a reconnect costs)
    read_ratio: float | None = None  # wall time / media time while reading; ~1.0 = keeping up live
    problems: list[str] = field(default_factory=list)


def _opts(url: str) -> list[str]:
    return ["-rtsp_transport", "tcp", "-timeout", "10000000"] if url.startswith("rtsp") else []


def probe_stream(url: str, seconds: float = 5.0) -> dict:
    """Read `seconds` of packets without decoding: codec, size, fps, keyframe interval, read ratio."""
    t = time.monotonic()
    args = [*_opts(url), *"-v error -select_streams v:0 -of json -show_entries".split(),
            "stream=codec_name,width,height:packet=pts_time,flags", "-read_intervals", f"%+{seconds}", url]
    r = subprocess.run([FFPROBE, *args], capture_output=True, text=True, timeout=seconds + 30)  # noqa: S603
    wall = time.monotonic() - t
    if r.returncode:
        raise RuntimeError(redact_text(r.stderr.strip()) or f"ffprobe exited {r.returncode}")
    j = json.loads(r.stdout)
    st = j["streams"][0]
    pk = [p for p in j.get("packets", []) if p.get("pts_time") not in (None, "N/A")]
    ts = sorted(float(p["pts_time"]) for p in pk)
    keys = sorted(float(p["pts_time"]) for p in pk if "K" in p.get("flags", ""))
    span = ts[-1] - ts[0] if len(ts) > 1 else 0.0
    return {"codec": st.get("codec_name"), "width": st.get("width"), "height": st.get("height"),
            "fps": (len(ts) - 1) / span if span else None,
            "keyframe_s": float(np.mean(np.diff(keys))) if len(keys) > 1 else None,
            "read_ratio": wall / span if span else None}


def first_frame_s(url: str, timeout_s: float = 20.0) -> float:
    t = time.monotonic()
    subprocess.run([FFMPEG, "-v", "error", "-nostdin", *_opts(url), "-i", url,  # noqa: S603
                    *"-map 0:v:0 -frames:v 1 -f null -".split()], check=True, capture_output=True,
                   timeout=timeout_s)
    return time.monotonic() - t


def judge(h: StreamHealth, profile: CameraProfile, live: bool = True) -> StreamHealth:
    """Compare a probe with the camera profile the GPU budget assumes; any problem fails the camera."""
    exp = profile.main_stream
    if (h.width, h.height) != (exp.width, exp.height):
        h.problems.append(f"resolution {h.width}x{h.height}, expected {exp.width}x{exp.height}")
    if h.fps is None or abs(h.fps - exp.fps) > 0.1 * exp.fps:
        h.problems.append(f"fps {h.fps and round(h.fps, 2)}, expected {exp.fps}")
    if CODECS.get(h.codec or "", h.codec) != exp.codec:
        h.problems.append(f"codec {h.codec}, expected {exp.codec}")
    if h.keyframe_s is not None and h.keyframe_s > 2.05:
        h.problems.append(f"keyframe every {h.keyframe_s:.1f} s; set the I-frame interval to <= 2 s")
    if live and h.first_frame_s is not None and h.first_frame_s > 5:
        h.problems.append(f"first frame after {h.first_frame_s:.1f} s")
    if live and h.read_ratio is not None and h.read_ratio > 1.15:
        h.problems.append(f"stream slower than real time (x{h.read_ratio:.2f}); check the switch/PoE link")
    h.ok = not h.problems
    return h


def check_camera(cam: StoreCamera, profile: CameraProfile, seconds: float = 5.0,
                 url: str | None = None) -> StreamHealth:
    h = StreamHealth(cam.camera_id)
    try:
        url = url or url_from_env(cam.rtsp_main_env)
        for k, v in probe_stream(url, seconds).items():
            setattr(h, k, v)
        h.first_frame_s = first_frame_s(url)
    except Exception as ex:  # noqa: BLE001 (report every camera, don't stop at the first dead one)
        h.problems.append(redact_text(str(ex))[:300])
        return h
    return judge(h, profile, live=url.startswith("rtsp"))


def check_store(cfg: StoreConfig, seconds: float = 5.0) -> list[StreamHealth]:
    """Probe every camera in parallel (I/O bound); one result per camera, in config order."""
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda c: check_camera(c, cfg.profile(c), seconds), cfg.cameras))


def _num(v: float | None, digits: int) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def health_table(rows: list[StreamHealth]) -> str:
    lines = [f"{'camera':8} {'ok':4} {'codec':6} {'size':11} {'fps':>6} {'key_s':>6} {'first_s':>7} problems"]
    for h in rows:
        size = f"{h.width}x{h.height}" if h.width else "-"
        lines.append(f"{h.camera_id:8} {'yes' if h.ok else 'NO':4} {h.codec or '-':6} {size:11} "
                     f"{_num(h.fps, 2):>6} {_num(h.keyframe_s, 1):>6} {_num(h.first_frame_s, 1):>7} "
                     f"{'; '.join(h.problems)}")
    return "\n".join(lines)


def health_json(rows: list[StreamHealth]) -> str:
    return json.dumps([asdict(h) for h in rows], indent=2)


def grab_frame(url: str, timeout_s: float = 20.0) -> np.ndarray:
    """One decoded BGR frame from a stream or file."""
    import cv2

    r = subprocess.run([FFMPEG, "-v", "error", "-nostdin", *_opts(url), "-i", url,  # noqa: S603
                        *"-map 0:v:0 -frames:v 1 -f image2pipe -c:v png -".split()],
                       capture_output=True, check=True, timeout=timeout_s)
    img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("could not decode a frame")
    return img


ZONE_COLORS = {"shelf": (0, 200, 255), "high_value": (0, 0, 255), "checkout": (255, 160, 0),
               "entry_exit": (0, 255, 0), "aisle": (200, 200, 200), "staff_only": (255, 0, 255)}


def draw_zones(img: np.ndarray, cam: StoreCamera) -> np.ndarray:
    """Overlay a camera's normalized zone polygons on a frame so the installer can check them."""
    import cv2

    h, w = img.shape[:2]
    for z in cam.zones:
        pts = np.array(to_pixels(z.polygon, w, h), np.int32)
        color = ZONE_COLORS.get(z.type.value, (255, 255, 255))
        cv2.polylines(img, [pts], True, color, max(2, w // 640))
        x, y = pts.min(axis=0)
        cv2.putText(img, z.id, (int(x) + 8, int(y) + 32), cv2.FONT_HERSHEY_SIMPLEX, w / 1600, color,
                    max(2, w // 960))
    return img


def preview(cfg: StoreConfig, out_dir: Path, camera_ids: list[str] | None = None) -> list[Path]:
    """Write <out_dir>/<camera>.jpg with zones drawn for every (or each listed) camera; stays on the box."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cam in cfg.cameras:
        if not camera_ids or cam.camera_id in camera_ids:
            p = out_dir / f"{re.sub(r'[^A-Za-z0-9_-]', '_', cam.camera_id)}.jpg"
            cv2.imwrite(str(p), draw_zones(grab_frame(url_from_env(cam.rtsp_main_env)), cam))
            written.append(p)
    return written
