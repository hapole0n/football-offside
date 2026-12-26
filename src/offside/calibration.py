"""From pixels to metres: a homography with its covariance.

The eight numbers of the homography are kept in scaled coordinates (picture centre and width, middle of the attacked
half), so that they have similar sizes. The covariance follows from the fit, everything that is measured later uses it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

_PITCH_MID, _PITCH_SCALE = np.array([85.0, 34.0]), 30.0


@dataclass(frozen=True)
class Calibration:
    h: np.ndarray
    cov: np.ndarray
    size: tuple[int, int]
    rms_px: float
    source: str

    @property
    def H(self) -> np.ndarray:
        """Pitch to picture, 3 x 3."""
        return matrix(self.h, self.size)

    def to_image(self, xy: np.ndarray) -> np.ndarray:
        return apply(self.H, xy)

    def to_pitch(self, uv: np.ndarray) -> np.ndarray:
        return apply(np.linalg.inv(self.H), uv)

    def error_px(self, other_h: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Distance in the picture between this calibration and another homography, at points of the pitch."""
        return np.linalg.norm(self.to_image(xy) - apply(other_h, xy), axis=-1)


class CalibrationError(ValueError):
    """The picture does not say enough about the position of the camera."""


def apply(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = p @ H[:, :2].T + H[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):  # points on the horizon
        return q[..., :2] / q[..., 2:]


def _frames(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w, h = size
    Ti = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]])
    Tp = np.array([[1, 0, -_PITCH_MID[0]], [0, 1, -_PITCH_MID[1]], [0, 0, _PITCH_SCALE]]) / _PITCH_SCALE
    return Ti, Tp


def matrix(h: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    Ti, Tp = _frames(size)
    return Ti @ np.append(h, 1.0).reshape(3, 3) @ Tp


def params(H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    Ti, Tp = _frames(size)
    n = np.linalg.inv(Ti) @ H @ np.linalg.inv(Tp)
    if abs(n[2, 2]) < 1e-12:
        raise CalibrationError("the middle of the half lies on the horizon")
    return (n / n[2, 2]).ravel()[:8]


def refine(
    residual: Callable[[np.ndarray], np.ndarray], h: np.ndarray, steps: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Newton with a little damping. Returns the parameters and the Jacobian at the end."""
    lam, r = 1e-4, residual(h)
    J = _jacobian(residual, h, r)
    for _ in range(steps):
        A, g = J.T @ J, J.T @ r
        try:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
        except np.linalg.LinAlgError as e:
            raise CalibrationError("the points or lines do not fix the camera") from e
        r2 = residual(h + step)
        if np.isfinite(r2).all() and r2 @ r2 <= r @ r:
            done = np.abs(step).max() < 1e-9
            h, r, lam = h + step, r2, lam / 5
            J = _jacobian(residual, h, r)
            if done:
                break
        else:
            lam *= 10
    return h, J


def _jacobian(f: Callable[[np.ndarray], np.ndarray], h: np.ndarray, r: np.ndarray) -> np.ndarray:
    J, e = np.empty((len(r), len(h))), 1e-6
    for k in range(len(h)):
        d = h.copy()
        d[k] += e
        with np.errstate(all="ignore"):
            J[:, k] = (f(d) - r) / e
    if not np.isfinite(J).all():
        raise CalibrationError("the points or lines do not fix the camera")
    return J


def _covariance(J: np.ndarray, sigma: float) -> np.ndarray:
    A = J.T @ J
    if np.linalg.cond(A) > 1e14:
        raise CalibrationError("the points or lines do not fix the camera")
    return np.linalg.inv(A) * sigma**2


def dlt(world: np.ndarray, image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Direct linear transform in the scaled coordinates, at least four points, no three of four on one line."""
    x, y = ((np.asarray(world, float) - _PITCH_MID) / _PITCH_SCALE).T
    u, v = ((np.asarray(image, float) - np.array(size) / 2) / size[0]).T
    o, z = np.ones_like(x), np.zeros_like(x)
    A = np.vstack(
        [np.stack([x, y, o, z, z, z, -u * x, -u * y, -u], 1), np.stack([z, z, z, x, y, o, -v * x, -v * y, -v], 1)]
    )
    _, s, Vt = np.linalg.svd(A)
    if s[7] < 1e-7 * s[0] or abs(Vt[-1, 8]) < 1e-9:
        raise CalibrationError("the points do not fix the camera, choose points that are not on one line")
    return (Vt[-1] / Vt[-1, 8])[:8]


def from_points(world: np.ndarray, image: np.ndarray, size: tuple[int, int], sigma_px: float = 1.5) -> Calibration:
    """Homography from clicked points. sigma_px: how exact the clicks are. More than four show their own error."""
    world, image = np.asarray(world, float), np.asarray(image, float)
    if len(world) < 4:
        raise CalibrationError(f"four points are needed, there are {len(world)}")

    def residual(h: np.ndarray) -> np.ndarray:
        return (apply(matrix(h, size), world) - image).ravel()

    h, J = refine(residual, dlt(world, image, size))
    r = residual(h)
    free = len(r) - 8
    seen = float(np.sqrt(r @ r / free)) if free > 0 else 0.0
    return Calibration(h, _covariance(J, max(sigma_px, seen)), size, float(np.sqrt(np.mean(r**2))), "points")


def line_residual(h: np.ndarray, size: tuple[int, int], lines: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Distance in pixels of uv from the projections of the pitch lines a x + b y + c = 0 (one line per pixel)."""
    m = np.linalg.inv(matrix(h, size))
    q = lines @ m
    return (q[:, 0] * uv[:, 0] + q[:, 1] * uv[:, 1] + q[:, 2]) / np.hypot(q[:, 0], q[:, 1])


def from_lines(
    h0: np.ndarray, lines: np.ndarray, uv: np.ndarray, size: tuple[int, int], floor_px: float = 1.0
) -> Calibration:
    """Homography from pixels on known lines. Neighbours share their error: at least floor_px is assumed."""
    h, J = refine(lambda p: line_residual(p, size, lines, uv), h0)
    r = line_residual(h, size, lines, uv)
    rms = float(np.sqrt(np.mean(r**2)))
    return Calibration(h, _covariance(J, max(floor_px, rms)), size, rms, "lines")
