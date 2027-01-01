"""Pictures: the simulated match as a camera sees it, and the result of the analysis on top of any picture.

Teams, colours and boards are invented. No real match, club or player is shown.
"""

from __future__ import annotations

from functools import cache

import cv2
import numpy as np

from . import pitch
from .calibration import Calibration
from .camera import Camera
from .figure import PARTS, Figure
from .scene import BALL_R, Box, Scene

Color = tuple[int, int, int]  # RGB everywhere in this module
GRASS: tuple[Color, Color] = ((58, 140, 62), (50, 126, 56))
KITS: dict[str, dict[str, Color]] = {
    "gold": {"shirt": (246, 186, 40), "shorts": (20, 20, 30), "sock": (246, 186, 40), "arm": (246, 186, 40)},
    "blue": {"shirt": (28, 60, 190), "shorts": (240, 240, 240), "sock": (28, 60, 190), "arm": (28, 60, 190)},
    "keeper": {"shirt": (214, 60, 150), "shorts": (214, 60, 150), "sock": (214, 60, 150), "arm": (214, 60, 150)},
    "referee": {"shirt": (18, 18, 18), "shorts": (18, 18, 18), "sock": (18, 18, 18), "arm": (18, 18, 18)},
}
SKIN: tuple[Color, ...] = ((236, 188, 150), (196, 138, 98), (122, 80, 54), (224, 172, 130))
HAIR: tuple[Color, ...] = ((50, 32, 20), (20, 16, 16), (150, 100, 40), (90, 50, 26))
VERDICT_COLOR: dict[str, Color] = {
    "offside": (226, 30, 30),
    "close": (250, 190, 30),
    "onside": (40, 220, 110),
    "cannot tell": (190, 190, 190),
}
_SHIFT = 4


def _poly(im: np.ndarray, uv: np.ndarray, color: Color, aa: bool = True) -> None:
    if np.isfinite(uv).all() and np.abs(uv).max() < 100000:
        cv2.fillPoly(
            im, [np.round(uv * (1 << _SHIFT)).astype(np.int32)], color, cv2.LINE_AA if aa else cv2.LINE_8, _SHIFT
        )


def _strip(H: np.ndarray, a, b, width: float = 0.12) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a) * width / 2
    n = np.array([-d[1], d[0]])
    return ground(H, np.array([a + n - d, b + n + d, b - n + d, a - n - d]))


def ground(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    q = np.asarray(xy, float) @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:]


def _clip_ground(H: np.ndarray, poly: np.ndarray) -> np.ndarray | None:
    """Projects a polygon of the ground, only the part in front of the camera."""
    near = 4.0
    w = poly @ H[2, :2] + H[2, 2]
    if (w <= near).all():
        return None
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if w[i] > near:
            out.append(poly[i])
        if (w[i] > near) != (w[j] > near):
            t = (near - w[i]) / (w[j] - w[i])
            out.append(poly[i] + t * (poly[j] - poly[i]))
    return ground(H, np.array(out))


def markings(im: np.ndarray, H: np.ndarray, color: Color = (244, 248, 240), width: float = 0.12) -> None:
    centre = np.linalg.inv(H) @ [im.shape[1] / 2, im.shape[0] / 2, 1.0]
    H = H * centre[2] * 60  # a homography has no scale of its own: here the middle of the picture gets the depth 60
    pairs = [(np.array(a), np.array(b)) for a, b in pitch.SEGMENTS]
    for c in pitch.CURVES:
        pairs += list(zip(c[:-1], c[1:], strict=True))
    for a, b in pairs:
        n = max(1, int(np.linalg.norm(b - a) / 8))
        p = a + np.linspace(0, 1, n + 1)[:, None] * (b - a)
        for q, r in zip(p[:-1], p[1:], strict=True):
            if min(q @ H[2, :2], r @ H[2, :2]) + H[2, 2] > 1:
                _poly(im, _strip(H, q, r, width), color)
    for x in (pitch.LENGTH - pitch.SPOT, pitch.SPOT):
        a = np.linspace(0, 2 * np.pi, 12)
        spot = np.stack([x + 0.14 * np.cos(a), pitch.MID + 0.14 * np.sin(a)], 1)
        if spot[0] @ H[2, :2] + H[2, 2] > 1:
            _poly(im, ground(H, spot), color)


@cache
def _crowd() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    row, seat = np.meshgrid(np.arange(26), np.arange(-20, 150, 0.62), indexing="ij")
    keep = rng.random(row.shape) < 0.86
    r, s = row[keep], seat[keep] + rng.uniform(-0.1, 0.1, keep.sum())
    xyz = np.stack([s, 77 + 0.85 * r, 2.4 + 0.5 * r], 1)
    shades = np.array(
        [(246, 186, 40), (28, 60, 190), (226, 226, 226), (60, 60, 70), (150, 40, 40), (90, 120, 150), (40, 90, 80)]
    )
    return xyz, shades[rng.choice(len(shades), len(xyz), p=[0.2, 0.17, 0.16, 0.2, 0.09, 0.1, 0.08])]


BOARDS = ["CEBULARZE", "KAPIBARY", "SECOND LAST DEFENDER", "LEVEL IS ONSIDE", "ARMS DO NOT COUNT"]


@cache
def _board(text: str, k: int) -> np.ndarray:
    im = np.full(
        (64, 700, 3), [(0, 0, 128), (0, 128, 128), (242, 178, 51), (208, 32, 32), (235, 235, 235)][k], np.uint8
    )
    ink = (0, 0, 100) if k in (2, 4) else (255, 255, 255)
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.6, 4)
    cv2.putText(im, text, ((700 - w) // 2, 48), cv2.FONT_HERSHEY_DUPLEX, 1.6, ink, 4, cv2.LINE_AA)
    return im


def stadium(cam: Camera) -> np.ndarray:
    """Pitch, boards and people, without players."""
    w, h = cam.size
    im = np.full((h, w, 3), (26, 30, 44), np.uint8)
    H = cam.H
    for i in range(-3, 23):
        x0, x1 = i * 5.25, (i + 1) * 5.25
        q = _clip_ground(H, np.array([[x0, -40], [x1, -40], [x1, 74], [x0, 74]], float))
        if q is not None:
            _poly(im, q, GRASS[i % 2], aa=False)
    markings(im, H)
    wall = cam.project(np.array([[-20, 76.5, 1.0], [150, 76.5, 1.0], [150, 76.5, 2.6], [-20, 76.5, 2.6]]))
    _poly(im, wall, (52, 58, 74))
    xyz, col = _crowd()
    uv, px = cam.project(xyz), cam.focal / cam.depth(xyz)
    seen = (uv[:, 0] > -20) & (uv[:, 0] < w + 20) & (uv[:, 1] > -20) & (uv[:, 1] < h)
    for (u, v), s, c in zip(uv[seen], px[seen], col[seen], strict=True):
        c = tuple(int(q) for q in c)
        a, b = max(1.0, 0.24 * s), max(1.0, 0.36 * s)
        cv2.rectangle(im, (int(u - a), int(v - b)), (int(u + a), int(v + b)), c, -1)
        cv2.circle(im, (int(u), int(v - b - 0.10 * s)), max(1, int(0.13 * s)), SKIN[int(v) % 4], -1)
    for i in range(-2, 15):
        x0 = i * 10.0
        c = np.array([[x0, 73.5, 1.1], [x0 + 9.9, 73.5, 1.1], [x0 + 9.9, 73.5, 0], [x0, 73.5, 0]])
        uv = cam.project(c).astype(np.float32)
        if uv[:, 0].max() < 0 or uv[:, 0].min() > w:
            continue
        tex = _board(BOARDS[i % 5], i % 5)
        M = cv2.getPerspectiveTransform(np.array([[0, 0], [700, 0], [700, 64], [0, 64]], np.float32), uv)
        mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), M, (w, h))
        warped = cv2.warpPerspective(tex, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        im[mask > 127] = warped[mask > 127]
    _goal(im, cam)
    return im


def _goal(im: np.ndarray, cam: Camera) -> None:
    g, lo, hi, z = pitch.LENGTH, pitch.MID - pitch.GOAL_WIDTH / 2, pitch.MID + pitch.GOAL_WIDTH / 2, pitch.GOAL_HEIGHT
    net = []
    for y in np.arange(lo, hi + 0.01, pitch.GOAL_WIDTH / 14):
        net += [((g, y, z), (g + 1.0, y, z)), ((g + 1.0, y, z), (g + 2.0, y, 0))]
    for q in np.linspace(0, 1, 7):
        net.append(((g + 1 + q, lo, z * (1 - q)), (g + 1 + q, hi, z * (1 - q))))
        net += [
            ((g + (1 + q) * t0, y, z * (1 - q)), (g + (1 + q) * 1.0, y, z * (1 - q))) for y in (lo, hi) for t0 in (0.0,)
        ]
    for a, b in net:
        p = np.round(cam.project(np.array([a, b])) * 16).astype(int)
        cv2.line(im, tuple(map(int, p[0])), tuple(map(int, p[1])), (176, 186, 190), 1, cv2.LINE_AA, 4)
    for a, b in [((g, lo, 0), (g, lo, z)), ((g, hi, 0), (g, hi, z)), ((g, lo, z), (g, hi, z))]:
        _capsule(im, cam, np.array(a, float), np.array(b, float), 0.06, (250, 250, 250))


def _capsule(im: np.ndarray, cam: Camera, a: np.ndarray, b: np.ndarray, r: float, color: Color) -> None:
    p, q = cam.project(a), cam.project(b)
    rp, rq = r * cam.focal / cam.depth(a), r * cam.focal / cam.depth(b)
    d = q - p
    t = np.arctan2(d[1], d[0])
    s = np.linspace(np.pi / 2, 3 * np.pi / 2, 9)
    left = p + rp * np.stack([np.cos(t + s), np.sin(t + s)], 1)
    right = q + rq * np.stack([np.cos(t + s + np.pi), np.sin(t + s + np.pi)], 1)
    _poly(im, np.vstack([left, right]), color)


def player(im: np.ndarray, cam: Camera, f: Figure) -> None:
    kit = KITS[f.team]
    A, B, r = f.parts()
    mid = cam.depth((A + B) / 2)
    order = np.argsort(-mid)
    skin, hair = SKIN[f.number % 4], HAIR[(f.number * 7 + 1) % 4]
    for i in order:
        kind = PARTS[i]
        color = {"skin": skin, "head": skin, "boot": (250, 250, 250) if f.number % 3 == 0 else (30, 30, 30)}.get(
            kind
        ) or kit[kind]
        if i >= 14:  # forearm
            color = skin
        shade = 0.82 if kind in ("shorts", "skin", "sock", "arm") and mid[i] > np.median(mid) else 1.0
        _capsule(im, cam, A[i], B[i], r[i], tuple(int(c * shade) for c in color))
        if kind == "head":
            top = B[i] + [0, 0, 0.045]
            _capsule(
                im, cam, top, top + [-0.03 * np.cos(f.heading), -0.03 * np.sin(f.heading), 0.02], r[i] * 0.92, hair
            )
            face = B[i] + [0.03 * np.cos(f.heading), 0.03 * np.sin(f.heading), -0.02]
            _capsule(im, cam, face, face, r[i] * 0.80, skin)


def _shadow(im: np.ndarray, cam: Camera, x: float, y: float, r: float) -> None:
    a = np.linspace(0, 2 * np.pi, 20)
    for k, c in ((1.0, (42, 108, 48)), (0.7, (36, 94, 42))):
        _poly(im, ground(cam.H, np.stack([x + 0.25 * r + r * k * 1.3 * np.cos(a), y + 0.55 * r * k * np.sin(a)], 1)), c)


def frame(scene: Scene, cam: Camera, *, background: np.ndarray | None = None, ball_z: float = BALL_R) -> np.ndarray:
    """The simulated picture, RGB."""
    im = (stadium(cam) if background is None else background).copy()
    everybody = [*scene.players, *scene.others]
    for f in everybody:
        _shadow(im, cam, f.x, f.y, 0.42)
    _shadow(im, cam, scene.ball[0], scene.ball[1], 0.12)
    items = [(cam.depth(np.array([f.x, f.y, 1.0])), f) for f in everybody]
    items.append((cam.depth(np.array([*scene.ball, ball_z])), None))
    for _, f in sorted(items, key=lambda t: -t[0]):
        if f is None:
            b = np.array([*scene.ball, ball_z])
            _capsule(im, cam, b, b, BALL_R * 1.25, (20, 20, 20))
            _capsule(im, cam, b, b, BALL_R, (255, 255, 255))
        else:
            player(im, cam, f)
    return im


def offside_line(
    im: np.ndarray,
    cal: Calibration,
    x: float,
    sigma: float,
    color: Color,
    *,
    people: np.ndarray | None = None,
    k: float = 1.96,
) -> np.ndarray:
    """The line across the pitch and the band in which it can be. people: mask of the players, they stay in front."""
    out = im.copy()
    if k * sigma > 0.07:
        band = im.copy()
        _poly(
            band,
            ground(
                cal.H,
                np.array([[x - k * sigma, 0], [x + k * sigma, 0], [x + k * sigma, 68], [x - k * sigma, 68]], float),
            ),
            color,
        )
        out = cv2.addWeighted(band, 0.38, out, 0.62, 0)
    _poly(out, _strip(cal.H, (x, 0.0), (x, 68.0), 0.14), color)
    if people is not None:
        out[people] = im[people]
    return out


def label_box(im: np.ndarray, b: Box, color: Color, width: int = 2) -> None:
    cv2.rectangle(im, (int(round(b.x1)), int(round(b.y1))), (int(round(b.x2)), int(round(b.y2))), color, width)


def drop(im: np.ndarray, cal: Calibration, b: Box, x: float, color: Color) -> None:
    """A thin vertical line from the shoulder to the ground and the foremost point on the ground."""
    foot = np.array([b.x2, b.y2])
    cv2.line(im, (int(foot[0]), int(b.y1)), (int(foot[0]), int(foot[1])), color, 1, cv2.LINE_AA)
    y = cal.to_pitch(foot[None])[0, 1]
    c = ground(cal.H, np.array([[x, y]]))[0]
    cv2.circle(im, (int(round(c[0])), int(round(c[1]))), 5, color, -1, cv2.LINE_AA)
    cv2.circle(im, (int(round(c[0])), int(round(c[1]))), 5, (0, 0, 0), 1, cv2.LINE_AA)
