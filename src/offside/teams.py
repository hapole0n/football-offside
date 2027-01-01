"""Splits players into two teams by the colour of the shirt. A third colour (goalkeeper, referee) is kept apart."""

from __future__ import annotations

import cv2
import numpy as np

from .finder import grass
from .scene import Box


def shirt_colour(rgb: np.ndarray, b: Box) -> np.ndarray | None:
    """Median colour of the chest in Lab, without the grass."""
    w, h = b.x2 - b.x1, b.y2 - b.y1
    x1, x2 = int(b.x1 + 0.25 * w), int(np.ceil(b.x2 - 0.25 * w))
    y1, y2 = int(b.y1 + 0.20 * h), int(np.ceil(b.y1 + 0.45 * h))
    c = rgb[max(0, y1) : y2, max(0, x1) : x2]
    if not c.size:
        return None
    p = c[~grass(c)]
    if len(p) < 4:
        return None
    lab = cv2.cvtColor(np.float32(p[None] / 255.0), cv2.COLOR_RGB2LAB)[0]
    return np.median(lab, axis=0)


def split(colours: list[np.ndarray | None], limit: float = 30.0) -> list[int | None]:
    """0 and 1 for the teams (0 is the larger one), None for the rest. limit: largest colour distance in a team."""
    have = [i for i, c in enumerate(colours) if c is not None]
    groups: list[list[int]] = [[i] for i in have]
    while len(groups) > 1:  # complete linkage: join the two closest groups while everybody in them is alike
        d = [
            (max(np.linalg.norm(colours[i] - colours[j]) for i in a for j in b), m, n)
            for m, a in enumerate(groups)
            for n, b in enumerate(groups)
            if m < n
        ]
        best, m, n = min(d)
        if best > limit:
            break
        groups[m] += groups.pop(n)
    groups.sort(key=lambda g: (-len(g), g[0]))
    out: list[int | None] = [None] * len(colours)
    for k, g in enumerate(groups[:2]):
        for i in g:
            out[i] = k
    return out
