"""Picks the YuNet face-detection backend (OpenCV DNN CUDA, ONNX Runtime CUDA or CPU) by running one real
inference on each, and drops to the CPU detector when the chosen one fails on a frame, so a missing or
flaky GPU never costs a clip or lets a face through.

Availability is tested by running, not by reading names: the pip OpenCV wheels still expose the CUDA
constants but have no CUDA inside, so the build's CUDA devices and DNN targets are checked, and ONNX Runtime
silently falls back to its CPU provider when asked for CUDA, so the provider the session really got is
checked. Every backend returns the same (x, y, w, h, score) rows at the same floors and NMS as the CPU
detector, so the blur, the manifest gate and the recall gates see the same boxes;
`scripts/bench_clip_export.py` compares the GPU boxes against the CPU's on real frames. The ONNX path
decodes YuNet's raw outputs the way OpenCV's FaceDetectorYN does (32-px padding, stride 8/16/32 grids,
sqrt(cls*obj), NMS) and needs the `onnx` package to lift the model's fixed 640x640 input, which its graph
does not actually depend on.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NMS, TOP_K = 0.3, 5000
STRIDES = (8, 16, 32)
RETRY_S = 600.0  # after a GPU failure on a frame, stay on CPU this long before probing again
GPU_NAMES = ("opencv-cuda", "onnxruntime-cuda")
Detect = Callable[[np.ndarray], np.ndarray | None]  # BGR frame -> rows of (x, y, w, h, score), or None
Prober = Callable[[str, Path], "tuple[DetectorBackend | None, str | None]"]  # name -> (backend, why not)


class BackendUnavailable(RuntimeError):
    """This backend cannot run on this box; the message says why."""


@dataclass(frozen=True)
class DetectorBackend:
    name: str
    make: Callable[[Path, float], Detect]  # (model, score floor) -> a detector for one clip's frames
    gpu: bool = True


def _cv2_make(backend_id: int | None = None, target_id: int | None = None) -> Callable[[Path, float], Detect]:
    def make(model: Path, floor: float) -> Detect:
        import cv2

        args = () if backend_id is None else (backend_id, target_id)
        net = cv2.FaceDetectorYN.create(str(model), "", (320, 320), floor, NMS, TOP_K, *args)

        def detect(img: np.ndarray) -> np.ndarray | None:
            net.setInputSize((img.shape[1], img.shape[0]))
            faces = net.detect(img)[1]
            return None if faces is None else faces[:, [0, 1, 2, 3, 14]]

        return detect

    return make


CPU = DetectorBackend("cpu", _cv2_make(), gpu=False)


def decode(outs: list[np.ndarray], padded_hw: tuple[int, int], floor: float) -> np.ndarray | None:
    """YuNet's 12 raw outputs (cls, obj, bbox, kps per stride) to NMS'd (x, y, w, h, score) rows."""
    import cv2

    boxes, scores = [], []
    ph, pw = padded_hw
    for k, stride in enumerate(STRIDES):
        cols = pw // stride
        cls, obj, bbox = (np.clip(outs[k][0, :, 0], 0, 1), np.clip(outs[3 + k][0, :, 0], 0, 1),
                          outs[6 + k][0])
        idx = np.arange(cls.size)
        r, c = idx // cols, idx % cols
        score = np.sqrt(cls * obj)
        w, h = np.exp(bbox[:, 2]) * stride, np.exp(bbox[:, 3]) * stride
        x, y = (c + bbox[:, 0]) * stride - w / 2, (r + bbox[:, 1]) * stride - h / 2
        keep = score >= floor
        boxes.append(np.stack([x, y, w, h], 1)[keep])
        scores.append(score[keep])
    box, score = np.concatenate(boxes), np.concatenate(scores)
    if not len(box):
        return None
    # OpenCV's FaceDetectorYN suppresses on integer rects; float ones flip near-threshold overlaps
    ints = box.astype(np.int32).tolist()
    kept = np.asarray(cv2.dnn.NMSBoxes(ints, score.tolist(), floor, NMS, 1.0, TOP_K)).reshape(-1)
    return np.column_stack([box[kept], score[kept]]) if kept.size else None


def _ort_make(model: Path, providers: list[str]) -> Callable[[Path, float], Detect]:
    """One shared session (thread-safe to run) whose detectors are per-clip closures over it."""
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(model))
    for d in list(proto.graph.input[0].type.tensor_type.shape.dim)[2:]:
        d.dim_param = "size"  # the graph reshapes with -1 and resizes by scale: any multiple of 32 runs
    del proto.graph.value_info[:]
    for o in proto.graph.output:
        o.type.tensor_type.ClearField("shape")  # their declared 6400/1600/400 rows are the 640x640 case only
    sess = ort.InferenceSession(proto.SerializeToString(), providers=providers)
    if sess.get_providers()[0] != providers[0]:
        raise BackendUnavailable(f"asked for {providers[0]}, onnxruntime opened {sess.get_providers()}")
    names = [o.name for o in sess.get_outputs()]

    def make(_model: Path, floor: float) -> Detect:
        def detect(img: np.ndarray) -> np.ndarray | None:
            import cv2

            h, w = img.shape[:2]
            ph, pw = -(-h // 32) * 32, -(-w // 32) * 32
            pad = cv2.copyMakeBorder(img, 0, ph - h, 0, pw - w, cv2.BORDER_CONSTANT, value=0)
            blob = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32)
            return decode(sess.run(names, {sess.get_inputs()[0].name: blob}), (ph, pw), floor)

        return detect

    return make


def _build(name: str, model: Path) -> DetectorBackend:
    """The named backend, or BackendUnavailable with the reason. Parity-test only: onnxruntime-cpu."""
    if name == "opencv-cuda":
        import cv2

        if not hasattr(cv2, "cuda") or cv2.cuda.getCudaEnabledDeviceCount() < 1:
            raise BackendUnavailable(f"opencv {cv2.__version__} has no CUDA build or CUDA device")
        if cv2.dnn.DNN_TARGET_CUDA not in cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA):
            raise BackendUnavailable("opencv's DNN module has no CUDA target")
        return DetectorBackend(name, _cv2_make(cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA))
    if name in ("onnxruntime-cuda", "onnxruntime-cpu"):
        try:
            import onnx  # noqa: F401
            import onnxruntime as ort
        except ImportError as ex:
            raise BackendUnavailable(f"{ex} (pip install onnxruntime-gpu onnx)") from ex
        provider = "CUDAExecutionProvider" if name.endswith("cuda") else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise BackendUnavailable(f"onnxruntime {ort.__version__} offers {ort.get_available_providers()}")
        return DetectorBackend(name, _ort_make(model, [provider]), gpu=name.endswith("cuda"))
    raise ValueError(f"unknown detector backend {name}")


def probe(name: str, model: Path) -> tuple[DetectorBackend | None, str | None]:
    """Build `name` and run it once on a 1280x720 frame: (backend, None) or (None, why not)."""
    try:
        backend = _build(name, model)
        backend.make(model, 0.2)(np.zeros((720, 1280, 3), np.uint8))
    except Exception as ex:  # noqa: BLE001 - any failure to open or run a GPU stack means: not usable
        return None, f"{type(ex).__name__}: {str(ex).splitlines()[0] if str(ex) else ''}"
    return backend, None


def choose(preference: str, model: Path, prober: Prober = probe) -> tuple[DetectorBackend, dict]:
    """The backend for `preference` ("auto", "cpu" or a name) and what each probed one said."""
    report: dict[str, str | None] = {}
    for name in (*GPU_NAMES, "onnxruntime-cpu"):  # the last is for parity checks only, never auto
        if preference != name and not (preference == "auto" and name in GPU_NAMES):
            continue
        backend, report[name] = prober(name, model)
        if backend is not None:
            return backend, report
    return CPU, report


class DetectorSelector:
    """The detection backend clip export uses: chosen on first use, logged, shared by the worker threads."""

    def __init__(self, model: Path, preference: str = "cpu", say: Callable[[str], None] = print,
                 prober: Prober = probe,
                 clock: Callable[[], float] = time.time, state_file: Path | None = None) -> None:
        self.model, self.preference, self.say, self.prober = model, preference, say, prober
        self.clock, self.state_file = clock, state_file
        self.lock = threading.Lock()
        self.backend: DetectorBackend | None = None
        self.report: dict[str, str | None] = {}
        self.fallbacks, self.last_error, self.retry_at = 0, "", 0.0

    def get(self) -> DetectorBackend:
        with self.lock:
            if self.backend is None or (self.backend is CPU and self.retry_at
                                        and self.clock() >= self.retry_at):
                self.backend, self.report = choose(self.preference, self.model, self.prober)
                self.retry_at = 0.0
                tried = "; ".join(f"{n} {why or 'ok'}" for n, why in self.report.items())
                self.say(f"[clips] face detector: {self.backend.name}"
                         + (f"; probed {tried}" if tried else ""))
                self._save()
            return self.backend

    def demote(self, backend: DetectorBackend, error: str) -> None:
        """A frame failed on `backend` but was detected on CPU: use CPU for RETRY_S, then probe again."""
        with self.lock:
            if self.backend is not backend:
                return
            self.fallbacks += 1
            self.last_error, self.backend, self.retry_at = error, CPU, self.clock() + RETRY_S
            self.say(f"[clips] face detector {backend.name} failed, detecting on CPU instead: {error}")
            self._save()

    def status(self) -> dict:
        b = self.backend or CPU
        wanted = self.preference not in ("auto", "cpu")
        return {"backend": b.name, "gpu": b.gpu, "preference": self.preference, "probes": self.report,
                "fallbacks": self.fallbacks, "last_error": self.last_error,
                "degraded": bool(self.fallbacks and self.retry_at) or (wanted and not b.gpu)}

    def _save(self) -> None:
        if self.state_file is not None:
            from scs.site.live import write_json_atomic  # live imports config, which imports blur and us

            write_json_atomic(self.state_file, {**self.status(), "ts": self.clock()})


def read_state(store_dir: Path) -> dict | None:
    """What the clips role last wrote about its detector (state/detector.json), or None before it ran."""
    try:
        return json.loads((store_dir / "state" / "detector.json").read_text())
    except (OSError, ValueError):
        return None
