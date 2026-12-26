"""Where a player stands and how exactly that is known.

A box in the picture gives two things: the lowest foot (its bottom edge) and the side that is closer to the goal line.
The foremost point is taken on the ground, at the crossing of those two edges. Three errors are carried to the end
result: the camera (covariance of the homography), the edges of the box in pixels, and the body itself, because the box
also contains arms and the width of the shoulders. The last one was fitted on simulated players (`fit_body` in study.py)
and depends on the angle of view.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration, matrix
from .pitch import HALFWAY
from .rule import Lead
from .scene import Box

#: (true position - position from the box) in metres = BIAS @ [1, t+, t-], its spread = SIGMA @ [1, t+, t-].
#: t = metres along the pitch per metre of depth in the picture, t+ = max(t, 0), t- = max(-t, 0).
#: From `offside study` (fit_body), rounded to millimetres.
BIAS = np.array([-0.069, 0.163, 0.034])
SIGMA = np.array([0.075, 0.05, 0.045])


@dataclass(frozen=True)
class Positions:
    """Foremost points of n boxes: x in metres, with everything that is needed to compare two of them."""

    x: np.ndarray
    y: np.ndarray
    d_camera: np.ndarray  # (n, 8) derivative by the numbers of the homography
    own: np.ndarray  # (n,) variance that belongs to this box alone
    cov: np.ndarray  # (8, 8)

    def lead(self, i: int, j: int) -> Lead:
        """Lead of i over j. The error of the camera is common to both, so most of it cancels."""
        g = self.d_camera[i] - self.d_camera[j]
        return Lead(float(self.x[i] - self.x[j]), float(np.sqrt(g @ self.cov @ g + self.own[i] + self.own[j])))

    def sigma(self, i: int) -> float:
        g = self.d_camera[i]
        return float(np.sqrt(g @ self.cov @ g + self.own[i]))

    def lead_over(self, i: int, x: float = HALFWAY) -> Lead:
        return Lead(float(self.x[i] - x), self.sigma(i))


def _ground(h: np.ndarray, size: tuple[int, int], uv: np.ndarray) -> np.ndarray:
    q = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(matrix(h, size)).T
    return q[:, :2] / q[:, 2:]


def terms(t: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(t), np.maximum(t, 0), np.maximum(-t, 0)], -1)


def slant(cal: Calibration, uv: np.ndarray) -> np.ndarray:
    """Metres along the pitch per metre across it for a point that moves straight down in the picture. 0 = level."""
    d = _ground(cal.h, cal.size, uv + [0, 1.0]) - _ground(cal.h, cal.size, uv - [0, 1.0])
    return d[:, 0] / d[:, 1]


def front_corner(boxes: list[Box]) -> np.ndarray:
    return np.array([[b.x2, b.y2] for b in boxes], float).reshape(-1, 2)


def locate(
    cal: Calibration, boxes: list[Box], sigma_px: float = 1.5, *, body: tuple[np.ndarray, np.ndarray] | None = None
) -> Positions:
    """Positions of players and balls (attack to the right of the picture)."""
    uv = front_corner(boxes)
    bias, spread = body or (BIAS, SIGMA)
    ball = np.array([b.label == "ball" for b in boxes])
    p = _ground(cal.h, cal.size, uv)
    du = (_ground(cal.h, cal.size, uv + [1.0, 0]) - p)[:, 0]
    dv = (_ground(cal.h, cal.size, uv + [0, 1.0]) - p)[:, 0]
    t = terms(slant(cal, uv))
    shift = np.where(ball, 0.0, t @ bias)
    own = np.where(ball, 0.10, np.maximum(t @ spread, 0.02)) ** 2 + (du**2 + dv**2) * sigma_px**2
    D, e = np.empty((len(uv), 8)), 1e-6
    for k in range(8):
        h = cal.h.copy()
        h[k] += e
        D[:, k] = (_ground(h, cal.size, uv) - p)[:, 0] / e
    return Positions(p[:, 0] + shift, p[:, 1], D, own, cal.cov)
