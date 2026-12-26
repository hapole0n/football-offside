"""The pitch: 105 x 68 m, its lines and the points that a person can click."""

from __future__ import annotations

import numpy as np

LENGTH, WIDTH = 105.0, 68.0
HALFWAY = LENGTH / 2
BOX_DEPTH, BOX_WIDTH = 16.5, 40.32
AREA_DEPTH, AREA_WIDTH = 5.5, 18.32
SPOT, RADIUS = 11.0, 9.15
GOAL_WIDTH, GOAL_HEIGHT = 7.32, 2.44
MID = WIDTH / 2


def _end(sign: int) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Lines of one penalty area, sign +1 for the goal at x = 105."""
    g = LENGTH if sign > 0 else 0.0
    out = []
    for depth, width in ((BOX_DEPTH, BOX_WIDTH), (AREA_DEPTH, AREA_WIDTH)):
        f, lo, hi = g - sign * depth, MID - width / 2, MID + width / 2
        out += [((f, lo), (f, hi)), ((f, lo), (g, lo)), ((f, hi), (g, hi))]
    return out


#: Straight lines as pairs of points.
SEGMENTS = [
    ((0.0, 0.0), (LENGTH, 0.0)),
    ((0.0, WIDTH), (LENGTH, WIDTH)),
    ((0.0, 0.0), (0.0, WIDTH)),
    ((LENGTH, 0.0), (LENGTH, WIDTH)),
    ((HALFWAY, 0.0), (HALFWAY, WIDTH)),
    *_end(1),
    *_end(-1),
]


def _arc(cx: float, cy: float, a0: float, a1: float, n: int) -> np.ndarray:
    a = np.linspace(a0, a1, n)
    return np.stack([cx + RADIUS * np.cos(a), cy + RADIUS * np.sin(a)], 1)


_half = np.arccos((BOX_DEPTH - SPOT) / RADIUS)
#: Curves as polylines: centre circle, the arcs in front of both penalty areas.
CURVES = [
    _arc(HALFWAY, MID, 0, 2 * np.pi, 73),
    _arc(LENGTH - SPOT, MID, np.pi - _half, np.pi + _half, 19),
    _arc(SPOT, MID, -_half, _half, 19),
]

#: Lines that the automatic finder may recognise: value of y (along the pitch) and of x (across it), at the attacked end.
ALONG = np.array([WIDTH, MID + BOX_WIDTH / 2, MID + AREA_WIDTH / 2, MID - AREA_WIDTH / 2, MID - BOX_WIDTH / 2, 0.0])
ACROSS = np.array([HALFWAY, LENGTH - BOX_DEPTH, LENGTH - AREA_DEPTH, LENGTH])

#: Names for `offside check --points`. "far" and "near" are seen from the camera.
POINTS: dict[str, tuple[float, float]] = {
    "corner-far": (LENGTH, WIDTH),
    "corner-near": (LENGTH, 0.0),
    "box-goal-far": (LENGTH, MID + BOX_WIDTH / 2),
    "box-goal-near": (LENGTH, MID - BOX_WIDTH / 2),
    "box-front-far": (LENGTH - BOX_DEPTH, MID + BOX_WIDTH / 2),
    "box-front-near": (LENGTH - BOX_DEPTH, MID - BOX_WIDTH / 2),
    "area-goal-far": (LENGTH, MID + AREA_WIDTH / 2),
    "area-goal-near": (LENGTH, MID - AREA_WIDTH / 2),
    "area-front-far": (LENGTH - AREA_DEPTH, MID + AREA_WIDTH / 2),
    "area-front-near": (LENGTH - AREA_DEPTH, MID - AREA_WIDTH / 2),
    "post-far": (LENGTH, MID + GOAL_WIDTH / 2),
    "post-near": (LENGTH, MID - GOAL_WIDTH / 2),
    "spot": (LENGTH - SPOT, MID),
    "arc-far": (LENGTH - BOX_DEPTH, MID + RADIUS * np.sin(_half)),
    "arc-near": (LENGTH - BOX_DEPTH, MID - RADIUS * np.sin(_half)),
    "arc-top": (LENGTH - SPOT - RADIUS, MID),
    "halfway-far": (HALFWAY, WIDTH),
    "halfway-near": (HALFWAY, 0.0),
    "circle-far": (HALFWAY, MID + RADIUS),
    "circle-near": (HALFWAY, MID - RADIUS),
}


def samples(step: float = 1.0, half: bool = True) -> np.ndarray:
    """Points on all the lines, about one per `step` metres. half: only the half with the attacked goal."""
    out = []
    for a, b in SEGMENTS:
        a, b = np.array(a), np.array(b)
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        out.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    out += CURVES
    p = np.vstack(out)
    return p[p[:, 0] >= HALFWAY - RADIUS] if half else p
