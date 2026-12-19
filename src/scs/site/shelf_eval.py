"""Synthetic shelf-interaction eval in three views: front-on (a generated figure, not a real person),
overhead (a drawn head and shoulders leaning over deep-stacked shelf tops, with glare and lighting steps),
and overhead_linger (the same, with the shopper staying over the shelf for 0-2 s after each reach).
Each view scores pose and box+motion paths for precision, recall and cost per frame."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scs.contracts import Event, FrameRef, Pose, Track
from scs.site.config import Interaction, StoreZone
from scs.site.hands import HandDetector
from scs.site.interaction import ShelfInteractionDetector
from scs.site.shelf import ACTIONS, MotionInteractionDetector, ShelfChange, covered_zones, person_boxes

FIGURE = Path(__file__).parent / "assets" / "selftest_figure.jpg"
FIGURE_BOX = (264, 7, 108, 332)  # the generated person in the asset (D-FINE box at 640x360)
W, H, FPS = 640, 360, 10.0
ZONES = [
    StoreZone(id="s1", type="shelf", polygon=[(0.08, 0.14), (0.56, 0.14), (0.56, 0.36), (0.08, 0.36)]),
    StoreZone(id="s2", type="shelf", polygon=[(0.08, 0.40), (0.56, 0.40), (0.56, 0.62), (0.08, 0.62)]),
]
SLOTS = 6


@dataclass(frozen=True)
class Truth:
    zone: str
    t_start: float
    t_end: float
    type: str


def sprite(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """A product box: a saturated colour with a label band and print lines (drawn, not photographed)."""
    import cv2

    hue = int(rng.integers(0, 180))
    hsv = np.full((h, w, 3), (hue, 200 + int(rng.integers(0, 55)), 150 + int(rng.integers(0, 90))), np.uint8)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.rectangle(img, (2, h // 3), (w - 3, h // 3 + h // 5), (245, 245, 245), -1)
    for y in range(h // 3 + 3, h // 3 + h // 5 - 2, 4):
        cv2.line(img, (5, y), (w - 6, y), (30, 30, 30), 1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (20, 20, 20), 1)
    return img


class Scene:
    def __init__(self, rng: np.random.Generator) -> None:
        import cv2

        self.rng = rng
        base = np.full((H, W, 3), (205, 210, 214), np.uint8)
        base[int(0.66 * H) :] = (150, 160, 170)  # floor
        for z in ZONES:
            x0, y0, x1, y1 = self.rect(z)
            base[y0:y1, x0:x1] = (228, 228, 224)  # plain shelf backing
            cv2.rectangle(base, (x0, y1 - 4), (x1, y1), (90, 70, 50), -1)  # shelf lip
        self.base = base
        fig = cv2.imread(str(FIGURE))
        assert fig is not None, FIGURE
        x, y, w, h = FIGURE_BOX
        self.figure = cv2.resize(fig[y : y + h, x : x + w], (int(w * 0.95), int(h * 0.95)))
        self.slots = {
            z.id: [sprite(rng, *self.slot_size(z)) if rng.random() < 0.7 else None for _ in range(SLOTS)]
            for z in ZONES
        }

    @staticmethod
    def rect(z: StoreZone) -> tuple[int, int, int, int]:
        return (
            int(z.polygon[0][0] * W),
            int(z.polygon[0][1] * H),
            int(z.polygon[2][0] * W),
            int(z.polygon[2][1] * H),
        )

    zones = ZONES
    linger = False  # only the lingering overhead scene sets it
    skin = (120, 150, 200)  # BGR of the drawn forearm and hand
    side = 0

    def person_x(self, rng: np.random.Generator, zone: StoreZone | None = None) -> int:
        return int(0.60 * W) + int(rng.integers(0, 30))

    @staticmethod
    def shoulder(px: int) -> tuple[int, int]:
        return px + 10, int(0.68 * H) - 120

    def wrist(self, aim: tuple[float, float], px: int) -> tuple[int, int]:
        """Where to draw the wrist so the pose detector's extended hand lands on aim."""
        elbow = ((px + 25 + aim[0]) / 2, aim[1])
        k = Interaction().hand_extend
        return int((aim[0] + k * elbow[0]) / (1 + k)), int((aim[1] + k * elbow[1]) / (1 + k))

    def entered(self, aim: tuple[float, float], z: StoreZone) -> bool:
        return aim[0] < self.rect(z)[2]

    def slot_size(self, z: StoreZone) -> tuple[int, int]:
        x0, y0, x1, y1 = self.rect(z)
        return (x1 - x0) // SLOTS - 6, y1 - y0 - 14

    def slot_xy(self, z: StoreZone, i: int) -> tuple[int, int]:
        x0, y0, x1, _ = self.rect(z)
        return x0 + i * ((x1 - x0) // SLOTS) + 3, y0 + 8

    def render(
        self,
        person_x: int | None,
        hand: tuple[int, int] | None,
        carry: np.ndarray | None,
        shift: tuple[int, int],
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None, list]:
        import cv2

        img = self.base.copy()
        for z in ZONES:
            for i, s in enumerate(self.slots[z.id]):
                if s is not None:
                    x, y = self.slot_xy(z, i)
                    img[y : y + s.shape[0], x : x + s.shape[1]] = s
        box, kps = None, []
        if person_x is not None:
            fh, fw = self.figure.shape[:2]
            y0 = int(0.68 * H) - fh + 60
            img[max(0, y0) : y0 + fh, person_x : person_x + fw] = self.figure[max(0, -y0) :, : W - person_x]
            shoulder = (person_x + fw // 4, y0 + int(0.22 * fh))
            x1, y1 = person_x, max(0, y0)
            x2, y2 = person_x + fw, min(H, y0 + fh)
            kps = [(person_x + fw / 2, y0 + 0.1 * fh, 0.9)] * 17
            if hand is not None:
                elbow = ((shoulder[0] + hand[0]) // 2, (shoulder[1] + hand[1]) // 2 + 10)
                cv2.line(img, shoulder, elbow, (60, 60, 140), 9)
                cv2.line(img, elbow, hand, (120, 150, 200), 7)
                cv2.circle(img, hand, 7, (120, 150, 200), -1)
                if carry is not None:
                    ch, cw = carry.shape[:2]
                    hx, hy = max(0, hand[0] - cw // 2), max(0, hand[1] - ch // 2)
                    img[hy : hy + ch, hx : hx + cw] = carry[: H - hy, : W - hx]
                x1 = min(x1, hand[0] - 10)
                kps[7] = (*elbow, 0.9)  # left elbow, wrist (COCO17): the reaching arm
                kps[9] = (hand[0] + self.rng.normal(0, 2), hand[1] + self.rng.normal(0, 2), 0.9)
            box = (x1, y1, x2, y2)
        moved = np.roll(img, shift, axis=(0, 1)).astype(np.float32)
        gain = 1 + self.rng.normal(0, 0.02)
        noisy = moved * gain + self.rng.normal(0, 2.5, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8), box, kps


OVERHEAD = [  # shelf tops from a ceiling camera; aisle down the middle, shelves left and right
    StoreZone(id="s1", type="shelf", polygon=[(0.04, 0.12), (0.34, 0.12), (0.34, 0.72), (0.04, 0.72)]),
    StoreZone(id="s2", type="shelf", polygon=[(0.66, 0.12), (0.96, 0.12), (0.96, 0.72), (0.66, 0.72)]),
]
DEPTH = 3  # products stacked front to back per slot; a reach takes or returns the front one


class OverheadScene(Scene):
    """Top-down: each slot holds DEPTH product tops (the back ones stay), a drawn head and shoulders lean in
    over the shelf front during a reach, glare comes and goes and the lights step up or down."""

    zones = OVERHEAD

    def __init__(self, rng: np.random.Generator) -> None:
        import cv2

        self.rng = rng
        base = np.full((H, W, 3), (120, 125, 130), np.uint8)  # aisle floor
        for z in self.zones:
            x0, y0, x1, y1 = self.rect(z)
            base[y0:y1, x0:x1] = (200, 204, 206)  # shelf top
            cv2.rectangle(base, (x0, y1 - 3), (x1, y1), (60, 50, 40), -1)  # shelf front edge
            for i in range(SLOTS):
                for d in range(DEPTH - 1):  # the stack behind the front product
                    x, y = self.slot_xy(z, i, d)
                    s = sprite(rng, *self.slot_size(z))
                    base[y : y + s.shape[0], x : x + s.shape[1]] = s
        self.base = base
        self.slots = {
            z.id: [sprite(rng, *self.slot_size(z)) if rng.random() < 0.7 else None for _ in range(SLOTS)]
            for z in self.zones
        }
        self.shirt = tuple(int(c) for c in rng.integers(40, 200, 3))
        self.lean = 0.0
        self.linger = False  # the shopper stays leaned over the shelf after the hand has left
        self.side = 0  # -1 / +1: the shelf the shopper is reaching into (left / right)
        self.glare: tuple[int, int] | None = None
        self.light = 1.0

    def person_x(self, rng: np.random.Generator, zone: StoreZone | None = None) -> int:
        """Stand in the aisle, a little toward the target shelf so the reach never crosses the other one."""
        mid = int(0.47 * W) + int(rng.integers(0, int(0.06 * W)))  # shoulders stay clear of both shelves
        if zone is None:
            return mid
        return mid - 25 if zone.id == "s1" else mid + 25

    @staticmethod
    def shoulder(px: int) -> tuple[int, int]:
        return px, int(0.55 * H)

    def wrist(self, aim: tuple[float, float], px: int) -> tuple[int, int]:
        sx, sy = self.shoulder(px)  # elbow drawn halfway: solve wrist + k * (wrist - elbow) = aim
        k = Interaction().hand_extend / 2
        return int((aim[0] + k * sx) / (1 + k)), int((aim[1] + k * sy) / (1 + k))

    def entered(self, aim: tuple[float, float], z: StoreZone) -> bool:
        x0, _, x1, _ = self.rect(z)
        return x0 <= aim[0] <= x1

    def slot_size(self, z: StoreZone) -> tuple[int, int]:
        x0, y0, x1, y1 = self.rect(z)
        return (x1 - x0) // SLOTS - 6, (y1 - y0) // DEPTH - 6

    def slot_xy(self, z: StoreZone, i: int, depth: int = DEPTH - 1) -> tuple[int, int]:
        x0, y0, x1, y1 = self.rect(z)
        return x0 + i * ((x1 - x0) // SLOTS) + 3, y0 + depth * ((y1 - y0) // DEPTH) + 3

    def render(
        self,
        person_x: int | None,
        hand: tuple[int, int] | None,
        carry: np.ndarray | None,
        shift: tuple[int, int],
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None, list]:
        import cv2

        img = self.base.copy()
        for z in self.zones:
            for i, s in enumerate(self.slots[z.id]):
                if s is not None:
                    x, y = self.slot_xy(z, i)
                    img[y : y + s.shape[0], x : x + s.shape[1]] = s
        box, kps = None, []
        if person_x is not None:
            sx, sy = self.shoulder(person_x)
            self.lean = 0.5 * self.lean + 0.5 * (1.0 if hand is not None or self.linger else 0.0)
            cy = sy - int(95 * self.lean)  # leaning in: the head and shoulders cover the shelf front
            if self.linger:  # leaning over the shelf just reached: head and shoulders cover its inner part
                sx += self.side * 62
            cv2.ellipse(img, (sx, cy), (62, 26), 0, 0, 360, self.shirt, -1)
            cv2.circle(img, (sx, cy - 6), 21, (45, 40, 38), -1)  # top of the head: hair, never a face
            x1, y1, x2, y2 = sx - 62, cy - 27, sx + 62, min(H, cy + 26)
            kps = [(float(sx), float(cy - 6), 0.9)] * 17
            if hand is not None:
                arm = (sx - 40, cy)
                elbow = ((arm[0] + hand[0]) // 2, (arm[1] + hand[1]) // 2)
                cv2.line(img, arm, elbow, self.shirt, 13)
                cv2.line(img, elbow, hand, self.skin, 9)
                cv2.circle(img, hand, 9, self.skin, -1)
                if carry is not None:
                    ch, cw = carry.shape[:2]
                    hx, hy = max(0, hand[0] - cw // 2), max(0, hand[1] - ch // 2)
                    img[hy : hy + ch, hx : hx + cw] = carry[: H - hy, : W - hx]
                x1, y1 = min(x1, hand[0] - 12), min(y1, hand[1] - 12)
                x2, y2 = max(x2, hand[0] + 12), max(y2, hand[1] + 12)  # the person box holds the whole arm
                kps[7] = (*elbow, 0.9)
                kps[9] = (hand[0] + self.rng.normal(0, 2), hand[1] + self.rng.normal(0, 2), 0.9)
            box = (max(0, x1), max(0, y1), min(W, x2), y2)
        if self.rng.random() < 0.02:  # glare from a lamp or the fridge door comes or goes
            z = self.zones[int(self.rng.integers(0, 2))]
            x0, y0, x1, y1 = self.rect(z)
            self.glare = (
                None if self.glare else (int(self.rng.integers(x0, x1)), int(self.rng.integers(y0, y1)))
            )
        if self.rng.random() < 0.02:  # a lighting step that stays
            self.light = float(np.clip(self.light + self.rng.choice([-0.12, 0.12]), 0.8, 1.2))
        lit = np.roll(img, shift, axis=(0, 1)).astype(np.float32) * self.light
        if self.glare:
            yy, xx = np.mgrid[0:H, 0:W]
            gx, gy = self.glare
            lit += 70 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * 22.0**2))[..., None]
        noisy = lit * (1 + self.rng.normal(0, 0.02)) + self.rng.normal(0, 2.5, lit.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8), box, kps


class LingeringScene(OverheadScene):
    """Overhead, where the shopper keeps head and shoulders over the shelf for 0-2 s after each reach."""

    def linger_frames(self, rng: np.random.Generator) -> int:
        return int(rng.integers(0, 2 * int(FPS) + 1))


SCENES = {"front": Scene, "overhead": OverheadScene, "overhead_linger": LingeringScene}


def episodes(seed: int, n: int, view: str = "front", scripted: list | None = None, skin: tuple | None = None):  # noqa: ANN201 (a generator of frames and the truth they carry)
    """Frames (ts, image, person box, keypoints) for n reaches, and their ground truth."""
    rng = np.random.default_rng(seed)
    scene = SCENES[view](rng)
    if skin is not None:  # hand-detector training: the same scenes with other skin tones
        scene.skin = skin
    truth: list[Truth] = []
    frames = []
    t = 0.0
    for k in range(n):
        z = scene.zones[int(rng.integers(0, 2))]
        slots = scene.slots[z.id]
        full = [i for i, s in enumerate(slots) if s is not None]
        empty = [i for i, s in enumerate(slots) if s is None]
        kind = ACTIONS[int(rng.integers(0, 3))]
        if kind == "pickup" and not full or kind == "put_back" and not empty:
            kind = "touch"
        i = int(rng.choice(empty if kind == "put_back" else full or range(SLOTS)))
        sx, sy = scene.slot_xy(z, i)
        sw, sh = scene.slot_size(z)
        target = (sx + sw // 2, sy + sh // 2)
        px = scene.person_x(rng, z)
        scene.side = -1 if z.id == "s1" else 1
        held = sprite(rng, sw, sh) if kind == "put_back" else None
        shift = (0, 0)
        steps = [("idle", None)] * 5 + [("in", k / 4) for k in range(1, 5)] + [("hold", 1.0)] * 4
        steps += [("out", 1 - k / 4) for k in range(1, 5)]
        linger = getattr(scene, "linger_frames", lambda _: 0)(rng)
        if scripted is not None:  # replay the same reaches with a chosen lingering time per reach
            linger = scripted[k]
        steps += [("linger", None)] * linger + [("idle", None)] * 6
        t_start = t_end = None
        for phase, frac in steps:
            if phase == "hold" and frac == 1.0 and kind == "pickup" and slots[i] is not None:
                held, slots[i] = slots[i], None
            if phase == "out" and kind == "put_back" and held is not None:
                slots[i], held = held, None
            scene.linger = phase == "linger"
            hand = None
            if frac is not None:
                start = scene.shoulder(px)
                aim = (start[0] + (target[0] - start[0]) * frac, start[1] + (target[1] - start[1]) * frac)
                hand = scene.wrist(aim, px)
                if scene.entered(aim, z):
                    t_start = t if t_start is None else t_start
                    t_end = t
            if rng.random() < 0.03:
                shift = (int(rng.integers(-2, 3)), int(rng.integers(-2, 3)))  # a camera nudge that stays
            img, box, kps = scene.render(px, hand, held if phase in ("in", "hold", "out") else None, shift)
            frames.append((t, img, box, kps))
            t += 1 / FPS
        truth.append(Truth(z.id, t_start or t, t_end or t, kind))
        t += 1.0
    return frames, truth


@lru_cache(maxsize=1)
def hand_detector() -> HandDetector:
    """Fitted once per process on generated overhead scenes (never the eval seed)."""
    return HandDetector.fit()


PASSES = 3  # motion_hand timing passes; the best per-pass mean is gated, so transient load cannot fail it


def run(
    path: str, frames: list, cfg: Interaction, zones: list[StoreZone] = ZONES
) -> tuple[list[Event], float]:
    """Events from one reach path over the frames, and the mean wall-clock ms per frame."""
    pose_det = ShelfInteractionDetector("cam", zones, cfg)
    motion = MotionInteractionDetector(
        "cam", zones, cfg, hands=hand_detector() if path == "motion_hand" else None
    )
    change = ShelfChange("synthetic", "cam", zones, emit_never_cleared=cfg.emit_never_cleared)
    out: list[Event] = []
    spent: list[float] = []
    for k, (ts, img, box, kps) in enumerate(frames):
        ref = FrameRef(camera_id="cam", epoch=0, seq=k, frame_idx=k, ts=ts, width=W, height=H)
        tracks = [Track(frame=ref, track_id=1, bbox=box, score=0.9)] if box else []
        t0 = time.perf_counter()
        if path == "pose":
            poses = [Pose(frame=ref, track_id=1, keypoints=kps, model_id="synthetic")] if box else []
            closed = pose_det.update(ref, poses, tracks)
            busy = {zid for (_, zid) in pose_det.visits}
        else:  # "motion" and "motion_hand"
            closed = motion.update(ref, img, tracks)
            busy = motion.busy
        out += change.update(
            img,
            busy,
            closed,
            covered_zones(zones, tracks, ref) if path == "pose" else (),
            ref.ts,
            person_boxes(tracks, ref),
        )
        spent.append(time.perf_counter() - t0)
    reaches = (
        pose_det.flush() if path == "pose" else motion.flush()
    )  # end of stream, as the live service does
    out += change.flush(reaches)  # unclassified: no settled after-view exists
    return out, 1000 * float(np.mean(spent)) if spent else 0.0


def score(events: list[Event], truth: list[Truth]) -> dict[str, dict[str, float]]:
    """Per type: precision, recall (a prediction matches a truth in the same zone overlapping in time)."""
    used: set[int] = set()
    hits = dict.fromkeys(ACTIONS, 0)
    pred = dict.fromkeys(ACTIONS, 0)
    for e in events:
        a = e.data["action"]
        if a is None:  # flushed at the end of the stream: counted apart, not scored
            continue
        pred[a] += 1
        for j, g in enumerate(truth):
            if (
                j not in used
                and g.zone == e.zone_id
                and e.ts <= g.t_end + 0.3
                and e.data["t_end"] >= g.t_start - 0.3
            ):
                used.add(j)
                hits[a] += g.type == a
                break
    gt = {a: sum(g.type == a for g in truth) for a in ACTIONS}
    return {
        a: {
            "precision": round(hits[a] / pred[a], 3) if pred[a] else 0.0,
            "recall": round(hits[a] / gt[a], 3) if gt[a] else 0.0,
            "n_truth": gt[a],
            "n_pred": pred[a],
        }
        for a in ACTIONS
    }


def evaluate(seed: int = 7, n: int = 60, view: str = "front") -> dict:
    frames, truth = episodes(seed, n, view)
    cfg = Interaction()
    report: dict = {
        "schema": "scs.site.shelf_eval/1",
        "episodes": n,
        "frames": len(frames),
        "size": f"{W}x{H}",
        "view": view,
    }
    for path in ("pose", "motion", *(("motion_hand",) if view.startswith("overhead") else ())):
        passes = [
            run(path, frames, cfg, SCENES[view].zones) for _ in range(PASSES if path == "motion_hand" else 1)
        ]
        events, ms = passes[0][0], min(m for _, m in passes)  # best pass: transient load inflates only some
        unclassified = sum(e.data["action"] is None for e in events)
        report[path] = {
            "ms_per_frame": round(ms, 2),
            "events": len(events) - unclassified,
            "unclassified_at_end_of_stream": unclassified,
            "by_type": score(events, truth),
        }
    return report


if __name__ == "__main__":
    print(json.dumps([evaluate(view=v) for v in SCENES], indent=1))
