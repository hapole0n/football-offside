"""A player as a set of thick lines in space. The simulation knows exactly where every part of the body is."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

#: Names of the parts, in the order of the rows of `Figure.parts`.
PARTS = [
    "shirt",
    "shirt",
    "shirt",
    "shorts",
    "shorts",
    "skin",
    "skin",
    "sock",
    "sock",
    "boot",
    "boot",
    "head",
    "arm",
    "arm",
    "arm",
    "arm",
]
COUNTS = np.array([p != "arm" for p in PARTS])


@dataclass(frozen=True)
class Figure:
    x: float
    y: float
    heading: float = 0.0  # radians, 0 runs towards the goal line
    phase: float = 0.0  # of the stride
    stride: float = 0.5  # radians, how far the legs swing, 0 stands
    lean: float = 0.1  # radians, forward
    height: float = 1.82
    team: str = "gold"
    number: int = 0

    def parts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Start and end points (n, 3) and radii (n,) in metres."""
        k = self.height / 1.75  # the parts below make a standing player of 1.75 m
        s, c, a = np.sin(self.phase), np.cos(self.phase), self.stride

        def leg(swing: float, bend: float, side: float) -> list[tuple[float, float, float]]:
            hip = (0.0, side * 0.10, 0.0)
            knee = (0.44 * np.sin(swing), side * 0.10, -0.44 * np.cos(swing))
            ankle = (knee[0] + 0.43 * np.sin(swing - bend), side * 0.10, knee[2] - 0.43 * np.cos(swing - bend))
            toe = (ankle[0] + 0.20 * np.cos(swing - bend), side * 0.12, ankle[2] + 0.20 * np.sin(swing - bend) - 0.02)
            return [hip, knee, ankle, toe]

        def arm(swing: float, side: float) -> list[tuple[float, float, float]]:
            shoulder = (0.50 * np.sin(self.lean), side * 0.20, 0.50 * np.cos(self.lean))
            elbow = (shoulder[0] + 0.29 * np.sin(swing), side * 0.27, shoulder[2] - 0.29 * np.cos(swing))
            hand = (
                elbow[0] + 0.27 * np.sin(swing + 0.9 * min(1, 2 * a)),
                side * 0.24,
                elbow[2] - 0.27 * np.cos(swing + 0.9 * min(1, 2 * a)),
            )
            return [shoulder, elbow, hand]

        left, right = leg(a * s, a * (1 + c) * 0.9, 1), leg(-a * s, a * (1 - c) * 0.9, -1)
        al, ar = arm(-1.1 * a * s, 1), arm(1.1 * a * s, -1)
        nx, nz = np.sin(self.lean), np.cos(self.lean)
        neck, head = (0.54 * nx, 0, 0.54 * nz), (0.54 * nx + 0.05, 0, 0.54 * nz + 0.17)
        rows = [
            ((0, 0.05, 0.05), (0.42 * nx, 0.09, 0.42 * nz), 0.11),
            ((0, -0.05, 0.05), (0.42 * nx, -0.09, 0.42 * nz), 0.11),
            (al[0], ar[0], 0.07),
            (left[0], left[1], 0.085),
            (right[0], right[1], 0.085),
            (left[1], _mix(left[1], left[2], 0.3), 0.055),
            (right[1], _mix(right[1], right[2], 0.3), 0.055),
            (_mix(left[1], left[2], 0.3), left[2], 0.055),
            (_mix(right[1], right[2], 0.3), right[2], 0.055),
            (left[2], left[3], 0.045),
            (right[2], right[3], 0.045),
            (neck, head, 0.105),
            (al[0], al[1], 0.05),
            (ar[0], ar[1], 0.05),
            (al[1], al[2], 0.04),
            (ar[1], ar[2], 0.04),
        ]
        A = np.array([r[0] for r in rows], float) * k
        B = np.array([r[1] for r in rows], float) * k
        r = np.array([r[2] for r in rows]) * k
        low = min((A[:, 2] - r).min(), (B[:, 2] - r).min())
        ch, sh = np.cos(self.heading), np.sin(self.heading)
        R = np.array([[ch, sh, 0], [-sh, ch, 0], [0, 0, 1]])
        at = np.array([self.x, self.y, -low])
        return A @ R + at, B @ R + at, r

    @property
    def foremost(self) -> float:
        """The largest x of the head, body and feet: the true position for the rule."""
        A, B, r = self.parts()
        return float((np.maximum(A[:, 0], B[:, 0]) + r)[COUNTS].max())

    def at(self, foremost: float) -> Figure:
        """The same player moved along the pitch until the foremost part is at the given x."""
        return replace(self, x=self.x + foremost - self.foremost)


def _mix(a, b, t: float):
    return tuple(p + t * (q - p) for p, q in zip(a, b, strict=True))
