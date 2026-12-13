"""Declarative camera settings pushed over ONVIF: reads each camera's resolution, fps, bitrate, GOP and NTP
server, changes only what differs from the store YAML, then re-reads to verify, so a replaced or factory-reset
camera is fixed by one command and a drifting one shows in /api/status instead of in bad footage.

Wanted values come from the camera's main-stream spec (profile, or the camera's own `main_stream` override)
and `camera_settings` (keyframe interval, NTP server); a field left as None is not managed. A camera that
already matches gets no Set call (idempotent). The camera's largest video encoder configuration is treated as
its main stream. Credentials are the user:password of the camera's RTSP URL env var, sent as WS-Security
digest and never printed.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import os
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET  # noqa: S405 (replies from our own LAN cameras)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone  # timezone.utc: datetime.UTC needs 3.11; Jetson runs 3.10
from typing import Any
from urllib.parse import unquote, urlsplit
from xml.sax.saxutils import escape

from scs.ingest.urls import redact_text
from scs.site.config import StoreCamera, StoreConfig

NS = {"s": "http://www.w3.org/2003/05/soap-envelope", "tds": "http://www.onvif.org/ver10/device/wsdl",
      "trt": "http://www.onvif.org/ver10/media/wsdl", "tt": "http://www.onvif.org/ver10/schema"}
WSSE = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
WSU = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
DIGEST = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest"
for _p, _u in NS.items():
    ET.register_namespace(_p, _u)


@dataclass(frozen=True)
class Settings:
    """One camera's main-stream settings; as a wanted value, None means unmanaged."""

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    bitrate_kbps: int | None = None
    gop: int | None = None
    ntp: str | None = None


@dataclass
class Outcome:
    camera_id: str
    drift: dict[str, tuple[Any, Any]]  # field -> (camera has, YAML wants), before any change
    remaining: dict[str, tuple[Any, Any]]  # the same after applying and re-reading
    applied: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and not self.remaining


def wanted(cfg: StoreConfig, cam: StoreCamera) -> Settings:
    s = cam.main_stream or cfg.profile(cam).main_stream
    return Settings(s.width, s.height, s.fps, s.bitrate_kbps, round(s.fps * cfg.camera_settings.keyframe_s),
                    cfg.camera_settings.ntp_server)


def diff(have: Settings, want: Settings) -> dict[str, tuple[Any, Any]]:
    out = {}
    for f in fields(Settings):
        w, h = getattr(want, f.name), getattr(have, f.name)
        if w is None:
            continue
        differs = h is None or (abs(h - w) > 0.01 if f.name == "fps" else h != w)
        if differs:
            out[f.name] = (h, w)
    return out


def credentials(cam: StoreCamera) -> tuple[str, str] | None:
    u = urlsplit(os.environ.get(cam.rtsp_main_env, ""))
    return (unquote(u.username), unquote(u.password or "")) if u.username else None


def _security(user: str, password: str) -> str:
    nonce, created = os.urandom(16), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017
    sha1 = hashlib.sha1(nonce + created.encode() + password.encode(), usedforsecurity=False)  # the standard
    digest = base64.b64encode(sha1.digest()).decode()
    return (f'<Security xmlns="{WSSE}"><UsernameToken><Username>{escape(user)}</Username>'
            f'<Password Type="{DIGEST}">{digest}</Password><Nonce>{base64.b64encode(nonce).decode()}</Nonce>'
            f'<Created xmlns="{WSU}">{created}</Created></UsernameToken></Security>')


def _num(el: ET.Element, path: str, cast: type) -> Any:
    text = el.findtext(path, namespaces=NS)
    return cast(float(text)) if text else None


def parse_video(el: ET.Element) -> Settings:
    return Settings(_num(el, "tt:Resolution/tt:Width", int), _num(el, "tt:Resolution/tt:Height", int),
                    _num(el, "tt:RateControl/tt:FrameRateLimit", float),
                    _num(el, "tt:RateControl/tt:BitrateLimit", int), _num(el, ".//tt:GovLength", int))


def patch_video(el: ET.Element, want: Settings) -> ET.Element:
    """A copy of a video encoder configuration with the wanted values written in; the rest is untouched."""
    el = copy.deepcopy(el)
    for path, value in (("tt:Resolution/tt:Width", want.width), ("tt:Resolution/tt:Height", want.height),
                        ("tt:RateControl/tt:FrameRateLimit", want.fps),
                        ("tt:RateControl/tt:BitrateLimit", want.bitrate_kbps), (".//tt:GovLength", want.gop)):
        node = el.find(path, NS)
        if value is not None and node is not None:
            node.text = f"{value:g}"
    return el


class Camera:
    """ONVIF device + media services of one camera."""

    def __init__(self, host: str, auth: tuple[str, str] | None, timeout_s: float = 5.0):
        self.host, self.auth, self.timeout_s = host, auth, timeout_s
        self._media: str | None = None

    def call(self, url: str, body: ET.Element) -> ET.Element:
        head = _security(*self.auth) if self.auth else ""
        env = (f'<s:Envelope xmlns:s="{NS["s"]}"><s:Header>{head}</s:Header>'
               f'<s:Body>{ET.tostring(body, encoding="unicode")}</s:Body></s:Envelope>')
        req = urllib.request.Request(url, data=env.encode(),  # noqa: S310 (LAN camera)
                                     headers={"Content-Type": "application/soap+xml; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310
                reply = ET.fromstring(r.read())  # noqa: S314
        except urllib.error.HTTPError as e:
            raise OSError(f"camera answered HTTP {e.code}") from None
        out = reply.find("s:Body", NS)[0]  # type: ignore[index]
        if out.tag == f"{{{NS['s']}}}Fault":
            raise OSError("camera refused: " + " ".join(out.itertext()).strip()[:120])
        return out

    @property
    def device(self) -> str:
        return f"http://{self.host}/onvif/device_service"

    @property
    def media(self) -> str:
        if self._media is None:
            caps = self.call(self.device, ET.Element(f"{{{NS['tds']}}}GetCapabilities"))
            self._media = (caps.findtext(".//tt:Media/tt:XAddr", namespaces=NS)
                           or f"http://{self.host}/onvif/media_service")
        return self._media

    def video(self) -> ET.Element:
        """The main stream: the largest of the camera's video encoder configurations."""
        reply = self.call(self.media, ET.Element(f"{{{NS['trt']}}}GetVideoEncoderConfigurations"))
        cfgs = reply.findall("trt:Configurations", NS)
        return max(cfgs, key=lambda c: (parse_video(c).width or 0) * (parse_video(c).height or 0))

    def ntp(self) -> str | None:
        reply = self.call(self.device, ET.Element(f"{{{NS['tds']}}}GetNTP"))
        manual = reply.find(".//tt:NTPManual", NS)
        if manual is None:
            return None
        return (manual.findtext("tt:DNSname", namespaces=NS)
                or manual.findtext("tt:IPv4Address", namespaces=NS))

    def read(self, with_ntp: bool) -> tuple[Settings, ET.Element]:
        el = self.video()
        return Settings(**{**asdict(parse_video(el)), "ntp": self.ntp() if with_ntp else None}), el

    def set_video(self, el: ET.Element) -> None:
        req = ET.Element(f"{{{NS['trt']}}}SetVideoEncoderConfiguration")
        ET.SubElement(req, f"{{{NS['trt']}}}Configuration", token=el.get("token", "")).extend(list(el))
        ET.SubElement(req, f"{{{NS['trt']}}}ForcePersistence").text = "true"
        self.call(self.media, req)

    def set_ntp(self, server: str) -> None:
        req = ET.Element(f"{{{NS['tds']}}}SetNTP")
        ET.SubElement(req, f"{{{NS['tds']}}}FromDHCP").text = "false"
        manual = ET.SubElement(req, f"{{{NS['tds']}}}NTPManual")
        v4 = server.replace(".", "").isdigit()
        ET.SubElement(manual, f"{{{NS['tt']}}}Type").text = "IPv4" if v4 else "DNS"
        ET.SubElement(manual, f"{{{NS['tt']}}}{'IPv4Address' if v4 else 'DNSname'}").text = server
        self.call(self.device, req)


def sync_camera(cam: StoreCamera, want: Settings, apply: bool) -> Outcome:
    """Compare one camera with `want`; with `apply` change only the differing groups, then re-read."""
    conn = Camera(cam.onvif_host or "", credentials(cam))
    try:
        have, el = conn.read(want.ntp is not None)
        drift = diff(have, want)
        if not (apply and drift):
            return Outcome(cam.camera_id, drift, drift)
        if drift.keys() - {"ntp"}:
            conn.set_video(patch_video(el, want))
        if "ntp" in drift and want.ntp:
            conn.set_ntp(want.ntp)
        return Outcome(cam.camera_id, drift, diff(conn.read(want.ntp is not None)[0], want), applied=True)
    except (OSError, ET.ParseError, TypeError, ValueError) as e:  # TypeError: reply without video config
        return Outcome(cam.camera_id, {}, {}, error=redact_text(f"{type(e).__name__}: {e}"))


def sync(cfg: StoreConfig, apply: bool = False, only: set[str] | None = None) -> list[Outcome]:
    cams = [c for c in cfg.cameras if c.onvif_host and (not only or c.camera_id in only)]
    with ThreadPoolExecutor(max_workers=max(1, len(cams))) as pool:
        return list(pool.map(lambda c: sync_camera(c, wanted(cfg, c), apply), cams))


def drift_report(cfg: StoreConfig) -> dict[str, Any]:
    """Read-only sync for /api/status: camera_id -> {"drift": {field: [camera, wanted]}, "error"}."""
    return {o.camera_id: {"drift": o.drift, "error": o.error} for o in sync(cfg)}
