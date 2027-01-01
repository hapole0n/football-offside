"""Detectors behind one interface: a picture goes in, boxes come out.

`ColourDetector` needs no model: everything on the grass that is not grass and not a painted line. It is made for drawn
pictures.
`OnnxDetector` runs a YOLO model exported to ONNX (YOLO11, YOLOv8), the file is not part of this repository.
`UltralyticsDetector` is the library of the first version. It is optional, because Ultralytics puts its code and models
under AGPL-3.0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from . import pitch
from .calibration import Calibration
from .finder import field, grass, line_distance
from .scene import Box

PERSON, BALL = 0, 32  # numbers of the classes in COCO


class Detector(Protocol):
    def detect(self, rgb: np.ndarray, cal: Calibration) -> list[Box]: ...


class FileDetector:
    """Boxes from JSON: [{"box": [x1, y1, x2, y2], "label": "player", "team": "gold"}, ...], only box is needed.

    The teams "keeper" and "referee" can be given alone, the others are then split by the colour of the shirt.
    """

    def __init__(self, path: str | Path):
        self.boxes = [
            Box(*map(float, d["box"]), d.get("label", "player"), d.get("team"))
            for d in json.loads(Path(path).read_text())
        ]

    def detect(self, rgb: np.ndarray, cal: Calibration) -> list[Box]:
        return self.boxes


class ColourDetector:
    def detect(self, rgb: np.ndarray, cal: Calibration) -> list[Box]:
        from .draw import markings

        h, w = rgb.shape[:2]
        on = field(rgb)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        pale = (hsv[..., 1] < 90) & (hsv[..., 2] > 110)
        paint = np.zeros((h, w, 3), np.uint8)
        markings(paint, cal.H, (255, 255, 255), 0.20)
        paint = cv2.dilate((paint[..., 0] > 20).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        thing = on & ~grass(rgb) & ~(pale & paint)
        gray = (thing & pale).astype(np.uint8)
        thin = gray.astype(bool) & ~cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        body = (thing & ~thin).astype(np.uint8)
        # white shorts on a painted line were taken away with the paint: fill the gap between the shirt and the socks
        gap = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((h // 30 | 1, 1), np.uint8)).astype(bool)
        body |= (gap & on & pale & paint).astype(np.uint8)
        joined = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(joined)
        out, balls = [], []
        for x, y, bw, bh, area in st[1:n]:
            foot = np.array([[x + bw / 2, y + bh]], float)
            at = cal.to_pitch(foot)
            if not (-3 < at[0, 1] < 71 and 20 < at[0, 0] < 106):
                continue
            if at[0, 0] > pitch.LENGTH - 0.3 and abs(at[0, 1] - pitch.MID) < pitch.GOAL_WIDTH:
                continue  # posts and net
            metre = float(np.linalg.norm(cal.to_image(at + [0.5, 0]) - cal.to_image(at - [0.5, 0])))
            box = [float(v) for v in (x, y, x + bw, y + bh)]
            if 1.1 * metre < bh < 2.3 * metre and 0.2 * metre < bw < 1.8 * metre and area < 1.5 * metre**2:
                out.append(Box(*box, "player"))
            elif (
                bh >= 0.5 * metre
                and bw >= 0.2 * metre
                and area > 0.1 * metre**2
                and _coloured(body, pale, x, y, bw, bh)
            ):
                out.append(Box(*box, "unclear"))  # two players, one behind the other, or a part of one
            elif 0.14 * metre < bw < 0.42 * metre and 0.6 < bw / bh < 1.7 and area > 0.6 * bw * bh and _off_paint(at):
                bright = float(rgb[y : y + bh, x : x + bw].reshape(-1, 3).min(1).mean()) / 255
                if bright > 0.45:
                    balls.append(Box(*box, "ball", None, bright * min(bw, bh) / max(bw, bh)))
        return out + sorted(balls, key=lambda b: -b.score)[:1]


def _coloured(body: np.ndarray, pale: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """Not only white and gray, so it is not a goal or a rest of a line."""
    b = body[y : y + h, x : x + w].astype(bool)
    return pale[y : y + h, x : x + w][b].mean() < 0.8


def _off_paint(at: np.ndarray) -> bool:
    """A white speck on a line, on the penalty spot or in the goal is not taken for the ball."""
    x, y = at[0]
    spot = np.hypot(x - pitch.LENGTH + pitch.SPOT, y - pitch.MID) < 0.6
    goal = x > pitch.LENGTH - 1.5 and abs(y - pitch.MID) < pitch.GOAL_WIDTH
    return not spot and not goal and line_distance(at)[0] > 0.3


def decode_yolo(
    raw: np.ndarray, scale: float, pad: tuple[float, float], conf: float = 0.25, iou: float = 0.45
) -> list[Box]:
    """Output of YOLOv8 and YOLO11, (4 + classes, anchors) or with a leading 1: centre, size and one score per class."""
    a = np.squeeze(raw)
    a = a.T if a.shape[0] < a.shape[1] else a
    out = []
    for cls, label in ((PERSON, "player"), (BALL, "ball")):
        s = a[:, 4 + cls]
        p, s = a[s > conf, :4].astype(float), s[s > conf]
        lo, hi = (p[:, :2] - p[:, 2:] / 2 - pad) / scale, (p[:, :2] + p[:, 2:] / 2 - pad) / scale
        for i in _nms(np.hstack([lo, hi]), s, iou):
            out.append(Box(*lo[i], *hi[i], label, None, float(s[i])))
    return out


def _nms(b: np.ndarray, s: np.ndarray, iou: float) -> list[int]:
    keep: list[int] = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for i in np.argsort(-s):
        k = np.array(keep, int)
        lo, hi = np.maximum(b[i, :2], b[k, :2]), np.minimum(b[i, 2:], b[k, 2:])
        inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
        if not (inter > iou * (area[i] + area[k] - inter)).any():
            keep.append(int(i))
    return keep


class OnnxDetector:
    def __init__(self, path: str | Path, conf: float = 0.25):
        import onnxruntime as ort

        self.net = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0]
        side = self.input.shape[-1]
        self.side = side if isinstance(side, int) else 1280
        self.conf = conf

    def detect(self, rgb: np.ndarray, cal: Calibration) -> list[Box]:
        h, w = rgb.shape[:2]
        k = self.side / max(h, w)
        small = cv2.resize(
            rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
        )
        x0, y0 = (self.side - small.shape[1]) // 2, (self.side - small.shape[0]) // 2
        im = np.full((self.side, self.side, 3), 114, np.uint8)
        im[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small
        raw = self.net.run(None, {self.input.name: im.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0]
        return decode_yolo(raw, k, (x0, y0), self.conf)


class UltralyticsDetector:
    def __init__(self, path: str = "yolo11n.pt", conf: float = 0.25):
        from ultralytics import YOLO

        self.model, self.conf = YOLO(path), conf

    def detect(self, rgb: np.ndarray, cal: Calibration) -> list[Box]:
        r = self.model.predict(rgb[..., ::-1], conf=self.conf, classes=[PERSON, BALL], verbose=False)[0]
        rows = zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), strict=True)
        return [Box(*b, "ball" if int(c) == BALL else "player", None, s) for b, c, s in rows]
