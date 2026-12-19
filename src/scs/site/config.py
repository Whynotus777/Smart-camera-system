"""Per-store configuration, validated once, so 50 stores are 50 YAML files and not 50 code forks.

It extends the frozen contracts (`SiteConfig`, `CameraInstall`, `Zone`) by subclassing, so pose
gating, geometry and eval accept these objects unchanged. Secrets never live here: cameras name
the env vars that hold their RTSP URLs (contracts convention). Privacy rules that must never be
switched on (audio, face recognition) are typed `Literal[False]`, so a config that tries fails
validation instead of silently recording.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from scs.contracts import CameraInstall, CameraProfile, SiteConfig, StreamSpec, Zone, ZoneType
from scs.site import blur
from scs.site.blur_people import PERSON_MODEL

PROFILES_DIR = Path(__file__).resolve().parents[3] / "configs" / "camera_profiles"


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoreZone(Zone):
    """A zone plus its place in the store, so a pickup event joins to the planogram's SKU list."""

    aisle: str | None = None
    planogram: str | None = None  # shelf/bay id in the store planogram, e.g. "A3-L"


class StoreCamera(CameraInstall):
    zones: list[StoreZone] = Field(default_factory=list)  # type: ignore[assignment]
    zones_version: int = Field(default=1, ge=1)  # bump on any polygon change; shelf events record it
    role: Literal["overhead", "shelf", "entrance", "checkout"] = "overhead"
    record: bool = True  # continuous segments to disk (stream copy, no GPU)
    analytics: bool = True  # decode + detect + track on the GPU
    pose: bool = True  # zone-gated pose + shelf-interaction events (needs analytics)
    onvif_host: str | None = None  # LAN address[:port] for ONVIF; credentials come from the RTSP URL env var
    main_stream: StreamSpec | None = None  # pushed to the camera instead of the profile's main stream

    @model_validator(mode="after")
    def _zones(self) -> StoreCamera:
        ids = [z.id for z in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.camera_id}: zone ids must be unique per camera")
        if self.pose and not self.analytics:
            raise ValueError(f"{self.camera_id}: pose needs analytics")
        return self


class Recording(_Cfg):
    segment_s: int = Field(default=60, ge=2, le=600)
    rtsp_transport: Literal["tcp", "udp"] = "tcp"
    stream: Literal["main", "sub"] = "main"


class Retention(_Cfg):
    segments_hours: float = Field(default=72, gt=0)  # raw continuous footage
    clips_days: float = Field(default=30, gt=0)  # event clips + their manifest files
    events_days: float = Field(default=90, gt=0)  # event rows (no pixels)
    disk_high_pct: float = Field(default=85, gt=0, lt=100)  # start evicting oldest footage
    disk_low_pct: float = Field(default=75, gt=0, lt=100)  # stop evicting
    sweep_s: float = Field(default=300, gt=0)  # how often the retention role runs a pass
    quarantine_hours: float = Field(default=24, gt=0, le=72)  # quarantined clips hold faces: keep briefly
    quarantine_reblur: bool = False  # try once to re-blur a quarantined clip with whole-person blur

    @model_validator(mode="after")
    def _watermarks(self) -> Retention:
        if self.disk_low_pct >= self.disk_high_pct:
            raise ValueError("disk_low_pct must be below disk_high_pct")
        return self


class Privacy(_Cfg):
    audio: Literal[False] = False  # hard rule: the recorder maps video only (-an)
    face_recognition: Literal[False] = False  # hard rule: no identification, no biometric templates
    blur_faces_on_export: bool = True  # pixelate faces in exported training clips
    blur_min_recall: float = Field(default=0.0, ge=0, le=1)  # CI gate: blur-stage face recall (blur_eval.py)
    blur_min_conf: float = Field(default=0.2, gt=0, lt=1)  # face detector floor: low on purpose, misses leak
    blur_dark_conf: float = Field(default=0.1, gt=0, lt=1)  # lower floor for dark and grayscale (IR) frames
    # CI recall floors per blur_variants name (all but clean, which is blur_min_recall)
    blur_min_recall_by_variant: dict[str, Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=dict)
    blur_people: Literal["off", "dfine"] = "dfine"  # "dfine": also blur heads of people with no face found
    blur_people_conf: float = Field(default=0.25, gt=0, lt=1)  # person floor: low on purpose, misses leak
    blur_people_every: int = Field(default=1, ge=1, le=30)  # person detector runs every N frames
    audit_every: int = Field(default=1, ge=1, le=300)  # post-blur audit: detector on every Nth frame
    audit_conf: float = Field(default=0.5, gt=0, lt=1)  # a face this confident in the output quarantines it
    blur_hold_frames: int = Field(default=6, ge=0, le=60)  # frames a box stays blurred after its last hit
    # video recall floors (blur_video_eval.py) per variant: clean, ir, low_light, motion
    blur_min_video_recall_by_variant: dict[str, Annotated[float, Field(ge=0, le=1)]] = Field(
        default_factory=dict)
    blur_work_side: int = Field(default=1280, ge=320)  # longest frame side the detector sees (px)
    blur_workers: int = Field(default=4, ge=1, le=16)  # clips blurred at once
    # clip export decode/encode: "auto" opens NVIDIA, VAAPI, QSV, Jetson in turn, first that works wins
    blur_video_path: Literal["auto", "cpu", "nvidia", "vaapi", "qsv", "jetson"] = "auto"
    # face detection backend: "auto" tries OpenCV DNN CUDA, then ONNX Runtime CUDA, else the CPU detector
    blur_detector: Literal["auto", "cpu", "opencv-cuda", "onnxruntime-cuda"] = "auto"


class Hours(_Cfg):
    """Opening hours in the site timezone (HH:MM, close may pass midnight); default 24/7 (a 7-Eleven)."""

    open: str = Field(default="00:00", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    close: str = Field(default="24:00", pattern=r"^(([01]\d|2[0-3]):[0-5]\d|24:00)$")

    def is_open(self, hour: int, minute: int) -> bool:
        o, c, m = (int(t[:2]) * 60 + int(t[3:]) for t in (self.open, self.close, f"{hour:02d}:{minute:02d}"))
        if o == c or (o, c) == (0, 1440):
            return True
        return o <= m < c if o < c else m >= o or m < c


class Interaction(_Cfg):
    zone_types: list[ZoneType] = Field(default_factory=lambda: [ZoneType.SHELF, ZoneType.HIGH_VALUE])
    wrist_min_conf: float = Field(default=0.3, ge=0, le=1)
    hand_extend: float = Field(default=0.25, ge=0, le=1)  # hand = wrist + k * (wrist - elbow)
    pose_wrist_extend: float = Field(default=0.0, ge=0, le=1)  # pose_wrists: hand = wrist + k*(wrist-elbow)
    still_pose_frames: int = Field(default=0, ge=0)  # frames at 10 fps a pose wrist held in a zone is a touch
    shadow_wrists: bool = False  # log the pose-wrist reaches beside production's
    emit_never_cleared: bool = False  # a reach whose zone never cleared goes out unclassified, not dropped
    queue_never_cleared: bool = True  # those reaches also go to the labelling queue
    shadow_merge_held_s: float = Field(default=0.0, ge=0)  # shadow only: join typed events this far apart
    pose_wrists: bool = False  # pose cameras: box + motion with the pose wrist as the hand (unvalidated)
    enter_frames: int = Field(default=2, ge=1)  # consecutive frames inside to open an interaction
    exit_frames: int = Field(default=3, ge=1)  # consecutive frames outside to close it
    max_s: float = Field(default=30, gt=0)  # force-close (a stocker leaning on a shelf)
    pre_roll_s: float = Field(default=4, ge=0)
    post_roll_s: float = Field(default=4, ge=0)


class Inference(_Cfg):
    detector: str = "dfine"  # scs.perception.detect.make_detector name
    detector_kwargs: dict[str, Any] = Field(default_factory=dict)
    tracker: Literal["bytetrack", "appearance"] = "appearance"
    pose_backend: str = "scs.perception.pose_rtmpose:RTMPoseTRT"  # module:Class implementing PoseBackend
    pose_kwargs: dict[str, Any] = Field(default_factory=dict)
    detect_fps: float = Field(default=10, gt=0)
    max_batch: int = Field(default=16, ge=1)
    batch_deadline_s: float = Field(default=0.02, gt=0)
    decode: Literal["auto", "nvdec", "software"] = "auto"
    people_per_camera: float = Field(default=3, ge=0)  # planning figure for the GPU budget only


class Labeling(_Cfg):
    auto_accept_min_conf: float = Field(default=0.8, gt=0, le=1)  # model labels below this go to a human
    human_review_types: list[str] = Field(  # event types or kinds a human always reviews, at any confidence
        default_factory=lambda: ["conceal_candidate", "safety_concern"])
    audit_sample_rate: float = Field(default=0.02, ge=0, le=0.5)  # share of auto-accepted clips spot-checked

    @model_validator(mode="after")
    def _safety_always_reviewed(self) -> Labeling:
        if missing := {"conceal_candidate", "safety_concern"} - set(self.human_review_types):
            raise ValueError(f"human_review_types must keep {sorted(missing)}")
        return self


class CameraSettings(_Cfg):
    """What cameras are set to over ONVIF (camconfig.py); resolution, fps and bitrate come from the camera's
    profile or its `main_stream` override, so the YAML stays the single source of truth."""

    keyframe_s: float = Field(default=1.0, gt=0, le=5)  # I-frame interval; the clip cutter assumes 1 s
    ntp_server: str | None = Field(default=None, pattern=r"^[A-Za-z0-9.-]+$")  # None: NTP unmanaged


class Upload(_Cfg):
    backend: Literal["off", "local", "s3"] = "off"  # where clips + manifests go (upload.py); never segments
    target: str = ""  # local: directory path; s3: bucket name (credentials come from the env file)
    prefix: str = ""  # key prefix in front of <site_id>/clips/... and <site_id>/manifests/...
    endpoint_url: str | None = None  # S3-compatible endpoint (MinIO, R2, B2); None means AWS
    part_mb: int = Field(default=8, ge=5, le=512)  # S3 parts must be >= 5 MiB except the last
    poll_s: float = Field(default=60, gt=0)

    @model_validator(mode="after")
    def _target(self) -> Upload:
        if self.backend != "off" and not self.target:
            raise ValueError(f"upload.backend {self.backend} needs upload.target")
        return self


class Dashboard(_Cfg):
    host: str = "127.0.0.1"  # local only; reach it over SSH, or bind 0.0.0.0 on a closed VLAN
    port: int = Field(default=8780, ge=1, le=65535)


class HA(_Cfg):
    """Warm standby (standby.py): a second box running only `status` and `standby` with this same file."""

    mode: Literal["primary", "standby"] = "primary"
    peer_url: str | None = None  # standby only: the primary's status URL, e.g. http://store-zero:8780
    poll_s: float = Field(default=5, gt=0)
    probe_timeout_s: float = Field(default=3, gt=0)
    down_polls: int = Field(default=3, ge=1)  # consecutive failed polls before the standby connects
    up_polls: int = Field(default=2, ge=1)  # consecutive healthy polls before it lets go
    backfill_to: Path | None = None  # standby only: the primary's store dir as mounted here; on handback the
    #                                  standby copies the segments the primary lacks into it (backfill.py)

    @model_validator(mode="after")
    def _peer(self) -> HA:
        if self.mode == "standby" and not self.peer_url:
            raise ValueError("ha.mode standby needs ha.peer_url")
        return self


class StoreConfig(SiteConfig):
    site_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}$")
    cameras: list[StoreCamera] = Field(min_length=1)  # type: ignore[assignment]
    data_root: Path = Path("/srv/scs")
    gpu: str = "rtx4090"  # key in scs.site.budget.GPUS
    recording: Recording = Recording()
    retention: Retention = Retention()
    privacy: Privacy = Privacy()
    hours: Hours = Hours()
    interaction: Interaction = Interaction()
    inference: Inference = Inference()
    dashboard: Dashboard = Dashboard()
    labeling: Labeling = Labeling()
    upload: Upload = Upload()
    camera_settings: CameraSettings = CameraSettings()
    ha: HA = HA()
    planograms: dict[str, list[str]] = Field(default_factory=dict)  # planogram id -> SKUs on that shelf face

    @model_validator(mode="after")
    def _unique_env(self) -> StoreConfig:
        envs = [c.rtsp_main_env for c in self.cameras]
        if len(envs) != len(set(envs)):
            raise ValueError("each camera needs its own rtsp_main_env")
        return self

    @property
    def store_dir(self) -> Path:
        return self.data_root / self.site_id

    def camera(self, camera_id: str) -> StoreCamera:
        for c in self.cameras:
            if c.camera_id == camera_id:
                return c
        raise KeyError(camera_id)

    def profile(self, camera: StoreCamera, profiles_dir: Path = PROFILES_DIR) -> CameraProfile:
        return CameraProfile.from_yaml(profiles_dir / f"{camera.profile_id}.yaml")

    @classmethod
    def load(cls, path: str | Path) -> StoreConfig:
        """Validate a store YAML; `extends: base.yaml` (beside it) is the base these keys go on top of."""
        path = Path(path)
        raw = yaml.safe_load(path.read_text())
        if base := raw.pop("extends", None):
            raw = {**yaml.safe_load((path.parent / base).read_text()), **raw}
        return cls.model_validate(raw)


def _polygon_ok(poly: list) -> bool:
    """A zone polygon needs distinct vertices, a positive area and no two non-adjacent edges that cross."""
    n = len(poly)
    if n < 3 or len({tuple(p) for p in poly}) != n:
        return False
    twice_area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    if abs(twice_area) < 1e-6:
        return False

    def side(a: tuple, b: tuple, c: tuple) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    edges = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            (a, b), (c, d) = edges[i], edges[j]
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return False
    return True


def check(cfg: StoreConfig, profiles_dir: Path = PROFILES_DIR) -> list[str]:
    """Problems the schema can't see: missing camera profiles, unset secrets, pose cameras without zones."""
    issues = [f"{c.camera_id}: no camera profile {c.profile_id!r}" for c in cfg.cameras
              if not (profiles_dir / f"{c.profile_id}.yaml").is_file()]
    issues += [f"{c.camera_id}: env var {c.rtsp_main_env} is not set" for c in cfg.cameras
               if not os.environ.get(c.rtsp_main_env)]
    if cfg.privacy.blur_faces_on_export and not blur.MODEL_PATH.is_file():
        issues.append(f"face blur model missing at {blur.MODEL_PATH}: run python -m scs.site fetch-models")
    if cfg.privacy.blur_faces_on_export and cfg.privacy.blur_people == "dfine" and not PERSON_MODEL.is_file():
        issues.append(f"person model missing at {PERSON_MODEL}: python -m scs.perception.detect_export dfine")
    issues += [f"{c.camera_id}: pose is on but no {'/'.join(cfg.interaction.zone_types)} zone is drawn"
               for c in cfg.cameras
               if c.pose and not any(z.type in cfg.interaction.zone_types for z in c.zones)]
    issues += [f"{c.camera_id}: zone {z.id} has a self-intersecting or degenerate polygon"
               for c in cfg.cameras for z in c.zones if not _polygon_ok(z.polygon)]
    if cfg.planograms:  # once the store's sheet is loaded, every referenced planogram id must be in it
        issues += [f"{c.camera_id}: zone {z.id} planogram {z.planogram!r} has no SKU list"
                   for c in cfg.cameras for z in c.zones if z.planogram and z.planogram not in cfg.planograms]
    return issues
