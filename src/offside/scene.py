"""Situations on the pitch with known truth: players, ball, and the exact answer of the rule."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .figure import Figure
from .pitch import HALFWAY, LENGTH, MID
from .rule import Lead, Ruling, judge

BALL_R = 0.11


@dataclass(frozen=True)
class Box:
    """A detection in pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str = "player"  # "ball", or "unclear" for a thing that is too large for one player
    team: str | None = None
    score: float = 1.0

    @property
    def array(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2])


@dataclass
class Scene:
    attackers: list[Figure]
    defenders: list[Figure]  # the goalkeeper is the last one
    ball: tuple[float, float]
    receiver: int = 0
    others: list[Figure] = field(default_factory=list)  # referee

    @property
    def players(self) -> list[Figure]:
        return [*self.attackers, *self.defenders]

    @property
    def line(self) -> float:
        """x of the second last opponent."""
        return sorted(d.foremost for d in self.defenders)[-2]

    @property
    def truth(self) -> Ruling:
        a = self.attackers[self.receiver].foremost
        return judge([Lead(a - d.foremost) for d in self.defenders], Lead(a - self.ball[0] - BALL_R), Lead(a - HALFWAY))


def box_of(f: Figure, cam: Camera) -> Box:
    """The exact box of a player in the picture."""
    A, B, r = f.parts()
    p = np.vstack([A, B])
    rad = np.tile(r, 2) * cam.focal / cam.depth(p)
    uv = cam.project(p)
    lo, hi = (uv - rad[:, None]).min(0), (uv + rad[:, None]).max(0)
    return Box(*lo, *hi, "player", f.team)


def ball_box(ball: tuple[float, float], cam: Camera, z: float = BALL_R) -> Box:
    c = np.array([ball[0], ball[1], z])
    u, v = cam.project(c)
    r = BALL_R * cam.focal / cam.depth(c)
    return Box(u - r, v - r, u + r, v + r, "ball")


def random_figure(rng: np.random.Generator, x: float, y: float, team: str, *, keeper: bool = False) -> Figure:
    """Somebody who runs, turns or stands. Attackers run towards the goal more often, defenders in every direction."""
    spread = 0.7 if team == "gold" else 1.6
    heading = float(rng.normal(0, spread))
    stride = 0.15 if keeper else float(rng.choice([rng.uniform(0.1, 0.3), rng.uniform(0.3, 0.8)], p=[0.4, 0.6]))
    return Figure(
        x,
        y,
        heading,
        float(rng.uniform(0, 2 * np.pi)),
        stride,
        float(rng.uniform(0.0, 0.1) + 0.3 * stride),
        float(rng.uniform(1.70, 1.94)),
        team,
    )


def random_scene(rng: np.random.Generator, margin: float) -> Scene:
    """The receiver is `margin` metres past the second last opponent (negative: behind)."""
    line = float(rng.uniform(72, 97))
    ys = rng.permutation(np.linspace(14, 54, 9)) + rng.uniform(-1.5, 1.5, 9)
    back = np.sort(rng.exponential(2.5, 3)) + 0.4
    defenders = [random_figure(rng, 0, ys[0], "blue").at(line)]
    defenders += [random_figure(rng, 0, ys[1 + i], "blue").at(line - back[i]) for i in range(3)]
    keeper = random_figure(rng, 0, MID + rng.uniform(-3, 3), "keeper", keeper=True)
    defenders.append(keeper.at(float(rng.uniform(max(line + 1.5, 99), LENGTH - 0.3))))
    attackers = [random_figure(rng, 0, ys[4], "gold").at(line + margin)]
    attackers += [random_figure(rng, 0, ys[5 + i], "gold").at(line - rng.uniform(1.0, 9.0)) for i in range(2)]
    passer = random_figure(rng, 0, ys[7], "gold").at(line - float(rng.uniform(6, 16)))
    return Scene([*attackers, passer], defenders, (passer.foremost + float(rng.uniform(0.4, 1.2)), passer.y), 0)


def add_referee(scene: Scene, rng: np.random.Generator) -> Scene:
    """A referee around the play, from a generator of its own: the situations of `random_scene` stay the same."""
    f = random_figure(rng, 0, float(rng.uniform(10, 58)), "referee")
    scene.others.append(f.at(min(scene.line + float(rng.uniform(-14, 8)), LENGTH - 1)))
    return scene
