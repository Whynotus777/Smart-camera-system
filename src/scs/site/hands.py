"""A top-down hand and forearm detector fitted on synthetic overhead scenes only (HOG plus colour patches,
two RBF SVMs, a stride-8 window scan refined to stride 4 around the best hits, inside person boxes), behind
the Detector protocol (Detection cls 'hand' or 'forearm'), so the box+motion shelf path sees the hand
instead of guessing it from motion."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from scs.contracts import Detection, FrameRef

WIN = 32  # px window, about one hand plus wrist in a 640x360 overhead frame
STRIDE = 8  # coarse scan step; promising windows are re-scored at half the step around them
REFINE = 4
KEEP = 6  # coarse hits refined per class
KEEP_RATE = 0.995  # share of RBF hits (scoring above -MARGIN) the linear stage must pass
SLACK = 0.1  # extra linear-score room below that, for windows unlike the training set
MARGIN = 0.5  # a coarse score this far below the decision boundary still earns a refinement
ITERS = 50000  # solver iterations: enough to converge, so the model does not depend on float rounding
C = 10.0  # SVM misclassification cost
GAMMA = 2.0  # RBF width, as a multiple of 1 / feature count
PAD = 16  # px of a person box searched around it, so a hand just outside the box is still seen
TRAIN_SEEDS = tuple(range(100, 124))  # never the eval seed (7)


HOG = None  # built on first use: constructing the descriptor per call is wasted work


def features(
    patches: np.ndarray, hsv: np.ndarray | None = None, gray: np.ndarray | None = None
) -> np.ndarray:
    """HOG of the grey patch plus a 4x4 HSV thumbnail (hue and saturation): shape and a weak colour cue.
    hsv and gray, when given, are the patch's already converted pixels (the scan converts its crop once)."""
    import cv2

    global HOG
    if HOG is None:
        HOG = cv2.HOGDescriptor((WIN, WIN), (16, 16), (8, 8), (8, 8), 9)
    out = []
    for i, p in enumerate(patches):
        colour = hsv[i] if hsv is not None else cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
        thumb = cv2.resize(colour[:, :, :2], (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        shape = np.asarray(
            HOG.compute(gray[i] if gray is not None else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)), np.float32
        )
        out.append(np.concatenate([shape.ravel(), thumb.ravel()]))
    return np.asarray(out, np.float32)


def _patch(img: np.ndarray, cx: float, cy: float) -> np.ndarray | None:
    h, w = img.shape[:2]
    x0, y0 = int(cx - WIN / 2), int(cy - WIN / 2)
    if x0 < 0 or y0 < 0 or x0 + WIN > w or y0 + WIN > h:
        return None
    return img[y0 : y0 + WIN, x0 : x0 + WIN]


def training_set(seeds: Sequence[int] = TRAIN_SEEDS) -> tuple[np.ndarray, np.ndarray]:
    """Patches and labels (0 background, 1 hand, 2 forearm) from generated overhead scenes, random skins."""
    from scs.site.shelf_eval import OVERHEAD, Scene, episodes

    patches: list[np.ndarray] = []
    labels: list[int] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        skin = tuple(int(c) for c in rng.integers(60, 235, 3))
        frames, _ = episodes(seed, 3, "overhead", skin=skin)
        for _, img, box, kps in frames:
            if box is None:
                continue
            body, elbow, wrist = np.array(kps[0][:2]), np.array(kps[7][:2]), np.array(kps[9][:2])
            reaching = bool(np.hypot(*(wrist - np.array(kps[8][:2]))) > 1)
            marks = [(0, body)]  # the head and shoulders are background
            if reaching:
                marks += [
                    (1, wrist),
                    (2, (wrist + elbow) / 2),
                    (0, (body + elbow) / 2),
                ]  # upper arm: background
            for label, c in marks:
                for jitter in ((0, 0), (3, -2), (-3, 2)) if label in (1, 2) else ((0, 0),):
                    p = _patch(img, c[0] + jitter[0], c[1] + jitter[1])
                    if p is not None:
                        patches.append(p)
                        labels.append(label)
            for k in range(
                14
            ):  # shelf products (hard: saturated colours) and the rest, clear of hand and forearm
                if k < 8:
                    x0, y0, x1, y1 = Scene.rect(OVERHEAD[k % 2])
                    c = rng.uniform((x0 + WIN / 2, y0 + WIN / 2), (x1 - WIN / 2, y1 - WIN / 2))
                else:
                    c = rng.uniform((WIN, WIN), (img.shape[1] - WIN, img.shape[0] - WIN))
                near = reaching and min(np.hypot(*(c - wrist)), np.hypot(*(c - (wrist + elbow) / 2))) < WIN
                p = None if near else _patch(img, c[0], c[1])
                if p is not None:
                    patches.append(p)
                    labels.append(0)
    return features(np.asarray(patches)), np.asarray(labels, np.int32)


@dataclass
class HandDetector:
    """Detector protocol: detect(batch) -> per-frame Detections of cls 'hand' / 'forearm'. regions (pixel
    boxes per frame, e.g. person boxes) limit the search; without them the whole frame is scanned."""

    svms: dict[int, object] = field(default_factory=dict)
    lines: dict[int, object] = field(default_factory=dict)  # cheap linear first stage per class
    floors: dict[int, float] = field(default_factory=dict)  # linear score a window needs to reach the RBF
    last_ms: float = 0.0

    @classmethod
    def fit(cls, seeds: Sequence[int] = TRAIN_SEEDS) -> HandDetector:
        import cv2

        x, y = training_set(seeds)
        out = cls()
        for label in (1, 2):
            svm = cv2.ml.SVM_create()  # type: ignore[attr-defined]
            svm.setType(cv2.ml.SVM_C_SVC)
            svm.setKernel(cv2.ml.SVM_RBF)
            svm.setC(C)
            svm.setGamma(GAMMA / x.shape[1])
            svm.setTermCriteria((cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, ITERS, 1e-3))
            svm.train(x, cv2.ml.ROW_SAMPLE, np.where(y == label, 1, -1).astype(np.int32))
            out.svms[label] = svm
            line = cv2.ml.SVM_create()  # type: ignore[attr-defined]
            line.setType(cv2.ml.SVM_C_SVC)
            line.setKernel(cv2.ml.SVM_LINEAR)
            line.setC(1.0)
            line.setTermCriteria((cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, ITERS, 1e-3))
            line.train(x, cv2.ml.ROW_SAMPLE, np.where(y == label, 1, -1).astype(np.int32))
            out.lines[label] = line
            rbf, lin = out.raw(svm, x), out.raw(line, x)
            out.floors[label] = (
                float(np.quantile(lin[rbf > -MARGIN], 1 - KEEP_RATE)) - SLACK
            )  # RBF hits that pass
        return out

    @staticmethod
    def raw(svm: object, feats: np.ndarray) -> np.ndarray:
        """Score of an OpenCV SVM on feature rows: positive is the target side."""
        import cv2

        return -svm.predict(feats, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel()  # type: ignore[attr-defined]

    def detect(
        self,
        batch: Sequence[tuple[FrameRef, np.ndarray]],
        regions: Sequence[Sequence[tuple[float, float, float, float]]] | None = None,
    ) -> list[list[Detection]]:
        import cv2

        t0 = time.perf_counter()
        out: list[list[Detection]] = []
        for k, (ref, img) in enumerate(batch):
            h, w = img.shape[:2]
            found: list[Detection] = []
            boxes = regions[k] if regions is not None else [(0.0, 0.0, float(w), float(h))]
            for bx0, by0, bx1, by1 in boxes:
                x0, y0 = max(0, int(bx0) - PAD), max(0, int(by0) - PAD)
                x1, y1 = min(w, int(bx1) + PAD), min(h, int(by1) + PAD)
                if x1 - x0 < WIN or y1 - y0 < WIN:
                    continue
                found += self._scan(img[y0:y1, x0:x1], x0, y0, ref, cv2)
            out.append(found)
        self.last_ms = 1000 * (time.perf_counter() - t0)
        return out

    def _scan(self, crop: np.ndarray, ox: int, oy: int, ref: FrameRef, cv2: object) -> list[Detection]:
        h, w = crop.shape[:2]
        names = {1: "hand", 2: "forearm"}

        def scores(spots: list[tuple[int, int]]) -> dict[int, np.ndarray]:
            hsv, gray = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)  # type: ignore[attr-defined]
            feats = features(  # patches unused when hsv and gray are given
                np.empty(len(spots), np.uint8),
                np.asarray([hsv[y : y + WIN, x : x + WIN] for x, y in spots]),
                np.asarray([gray[y : y + WIN, x : x + WIN] for x, y in spots]),
            )
            out = {}
            for k in names:  # the RBF scores only windows the linear stage lets through
                score = np.full(len(spots), -1e9)
                live = np.nonzero(self.raw(self.lines[k], feats) > self.floors[k])[0]
                if len(live):
                    score[live] = self.raw(self.svms[k], feats[live])
                out[k] = score
            return out

        coarse = [(x, y) for y in range(0, h - WIN + 1, STRIDE) for x in range(0, w - WIN + 1, STRIDE)]
        first = scores(coarse)
        best = {coarse[i] for k in names for i in np.argsort(-first[k])[:KEEP] if first[k][i] > -MARGIN}
        near = sorted(
            {
                (x + dx, y + dy)
                for x, y in best
                for dx in (-REFINE, 0, REFINE)
                for dy in (-REFINE, 0, REFINE)
                if 0 <= x + dx <= w - WIN and 0 <= y + dy <= h - WIN
            }
            - set(coarse)
        )
        spots = coarse + near
        second = scores(near) if near else {k: np.empty(0) for k in names}
        dets: list[Detection] = []
        for label, name in names.items():
            score = np.concatenate([first[label], second[label]])
            keep = np.nonzero(score > 0)[0]
            if not len(keep):
                continue
            boxes = [[spots[i][0], spots[i][1], WIN, WIN] for i in keep]
            for i in cv2.dnn.NMSBoxes(boxes, [float(score[k]) for k in keep], 0.0, 0.3).ravel():  # type: ignore[attr-defined]
                x, y = spots[keep[i]]
                s = float(1 / (1 + np.exp(-2 * score[keep[i]])))
                dets.append(
                    Detection(frame=ref, bbox=(ox + x, oy + y, ox + x + WIN, oy + y + WIN), score=s, cls=name)
                )
        return dets
