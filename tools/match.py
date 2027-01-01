"""Attacks for the films. Every picture is drawn, then judged by the same code as `offside check`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from offside import draw
from offside.camera import Camera, stand_camera
from offside.check import Report, check
from offside.figure import Figure
from offside.scene import Scene

FPS = 10


@dataclass
class Attack:
    """The defence steps up while the attacker runs. start: his lead in the first frame, speed: his gain in m/s."""

    seconds: float
    line: float
    start: float
    speed: float
    step_up: float = 0.55
    size: tuple[int, int] = (1160, 700)
    angle: float = 10.0
    view_m: float = 40.0
    setback: float = 34.0
    height: float = 15.0
    ahead: float = 3.0

    @property
    def camera(self) -> Camera:
        return stand_camera(
            self.line,
            self.angle,
            size=self.size,
            view_m=self.view_m,
            setback=self.setback,
            height=self.height,
            ahead=self.ahead,
        )

    def scene(self, t: float) -> Scene:
        line = self.line - self.step_up * t

        def run(
            foremost: float, y: float, v: float, phase: float, team: str, number: int, heading: float = 0.0
        ) -> Figure:
            stride = min(0.8, 0.12 + 0.13 * abs(v))
            f = Figure(
                0,
                y,
                heading,
                phase + 2.7 * abs(v) * t + 1.5 * t,
                stride,
                0.05 + 0.25 * stride,
                1.72 + 0.03 * (number % 6),
                team,
                number,
            )
            return f.at(foremost)

        back = np.pi  # defenders walk backwards out of their half, faces to the ball
        blue = [
            run(line, 42.5, self.step_up, 0, "blue", 4, back + 0.3),
            run(line - 0.9 - 0.1 * np.sin(t), 22.5, self.step_up, 2, "blue", 2, back - 0.4),
            run(line - 0.6 + 0.2 * np.sin(1.3 * t), 55, self.step_up, 1, "blue", 5, back),
            run(line - 6.5 - 0.4 * t, 28, 1.5, 3, "blue", 6, back),
            run(101.5 - 0.15 * t, 33.5, 0.4, 0, "keeper", 1, back),
        ]
        lead = self.start + self.speed * t
        gold = [
            run(line + lead, 31, self.speed + 2.5, 0, "gold", 9, 0.05),
            run(line - 4.6 + 0.35 * t, 48.5, 2.0, 1, "gold", 11, 0.1),
            run(line - 11.0 + 0.6 * t, 17.5, 1.8, 2, "gold", 8, 0.0),
            run(line - 9.5 + 0.5 * t, 59, 1.6, 4, "gold", 7, 0.1),
        ]
        roll = 0.35 + 0.35 * abs(np.sin(2.6 * t))
        return Scene(gold, blue, (gold[2].foremost + roll, 17.2))


@dataclass
class Shot:
    t: float
    scene: Scene
    rgb: np.ndarray
    report: Report

    @property
    def truth(self) -> float:
        return self.scene.truth.margin.metres


def play(a: Attack, every: int = 1) -> list[Shot]:
    cam = a.camera
    ground = draw.stadium(cam)
    out = []
    for i in range(0, round(a.seconds * FPS) + 1, every):
        s = a.scene(i / FPS)
        im = draw.frame(s, cam, background=ground)
        out.append(Shot(i / FPS, s, im, check(im)))
    return out
