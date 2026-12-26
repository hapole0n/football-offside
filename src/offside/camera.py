"""A pinhole camera without lens distortion, used by the simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """P maps metres on the pitch (x, y, z) to pixels, focal is in pixels."""

    P: np.ndarray
    position: np.ndarray
    focal: float
    size: tuple[int, int]

    def project(self, xyz: np.ndarray) -> np.ndarray:
        p = np.asarray(xyz, float) @ self.P[:, :3].T + self.P[:, 3]
        return p[..., :2] / p[..., 2:]

    def depth(self, xyz: np.ndarray) -> np.ndarray:
        """Distance along the axis of the camera in metres."""
        return np.asarray(xyz, float) @ self.P[2, :3] + self.P[2, 3]

    @property
    def H(self) -> np.ndarray:
        """Homography from the ground (z = 0) to the picture."""
        return self.P[:, [0, 1, 3]]


def look_at(position, target, focal: float, size: tuple[int, int] = (1920, 1080)) -> Camera:
    c, t = np.asarray(position, float), np.asarray(target, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    K = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])
    return Camera(K @ np.column_stack([R, -R @ c]), c, focal, size)


def stand_camera(
    line_x: float,
    angle_deg: float,
    *,
    setback: float = 30.0,
    height: float = 16.0,
    view_m: float = 42.0,
    size: tuple[int, int] = (1920, 1080),
    target_y: float = 32.0,
    ahead: float = 0.0,
) -> Camera:
    """A camera on the stand. angle_deg is the angle on the ground between the view and the offside line:
    0 means exactly level with the line, positive means the camera stands closer to the halfway line."""
    reach = target_y + setback
    target = np.array([line_x + ahead, target_y, 0.0])
    pos = np.array([target[0] - np.tan(np.radians(angle_deg)) * reach, -setback, height])
    focal = size[0] / view_m * float(np.linalg.norm(target - pos))
    return look_at(pos, target, focal, size)
