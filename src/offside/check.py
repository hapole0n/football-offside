"""One picture from the beginning to the decision."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import draw, finder, pitch
from .calibration import Calibration, CalibrationError, from_points
from .detect import ColourDetector, Detector
from .measure import Positions, locate
from .rule import Ruling, Verdict, judge
from .scene import Box
from .teams import shirt_colour, split

HIDDEN = "players closer to the goal line hide each other or belong to no team"
KEEPER = "not certain who the goalkeeper is, give --unseen"
STILL = "not certain who the goalkeeper is, name goalkeeper and referee in a file for --boxes"
USUAL = ", the lead is the one for a goalkeeper near his goal"
KEEPER_M = 11.0  # somebody in a third colour this close to a goal line that is in the picture is the goalkeeper


@dataclass
class Report:
    calibration: Calibration
    boxes: list[Box]
    positions: Positions
    attackers: list[int]
    opponents: list[int]
    ball: int | None
    rulings: dict[int, Ruling]
    receiver: int | None
    holder: int | None
    flipped: bool = False

    @property
    def ruling(self) -> Ruling:
        if self.receiver is None:
            if not self.attackers:
                return Ruling(
                    Verdict.UNKNOWN, "nobody found at the ball, so the attacking team is not known, give --team"
                )
            return Ruling(Verdict.UNKNOWN, "no attacker found apart from the one with the ball")
        return self.rulings[self.receiver]

    @property
    def second_last(self) -> int | None:
        return None if self.ruling.opponent is None else self.opponents[self.ruling.opponent]

    @property
    def line_x(self) -> float | None:
        """Position of the offside line in metres from the other goal line."""
        r = self.ruling
        return (
            None
            if r.margin is None or self.receiver is None
            else float(self.positions.x[self.receiver] - r.margin.metres)
        )

    def as_dict(self) -> dict:
        r, m = self.ruling, self.ruling.margin
        return {
            "decision": r.verdict.value,
            "reason": r.reason,
            "line": r.line,
            "margin_cm": None if m is None else round(100 * m.metres, 1),
            "error_95_cm": None if m is None else round(196 * m.sigma, 1),
            "line_to_goal_m": None if self.line_x is None else round(pitch.LENGTH - self.line_x, 2),
            "calibration": {"source": self.calibration.source, "rms_px": round(self.calibration.rms_px, 2)},
            "players": [
                {
                    "id": i,
                    "team": b.team,
                    "to_goal_m": round(pitch.LENGTH - float(self.positions.x[i]), 2),
                    "decision": self.rulings[i].verdict.value if i in self.rulings else None,
                }
                for i, b in enumerate(self.boxes)
                if b.label == "player"
            ],
            "ball_found": self.ball is not None,
            "unclear": sum(b.label == "unclear" for b in self.boxes),
        }

    def picture(self, rgb: np.ndarray, boxes: bool = True) -> np.ndarray:
        """The picture with the line, the band of the error and the players that matter."""
        im = rgb[:, ::-1].copy() if self.flipped else rgb.copy()
        r = self.ruling
        color = draw.VERDICT_COLOR[r.verdict.value]
        if self.line_x is not None and np.isfinite(r.margin.sigma):
            people = finder.field(im) & ~finder.grass(im)
            keep = np.zeros(people.shape, bool)
            for b in self.boxes:
                y1, y2, x1, x2 = (int(max(0, v)) for v in (b.y1, b.y2 + 1, b.x1, b.x2 + 1))
                keep[y1:y2, x1:x2] = True
            im = draw.offside_line(im, self.calibration, self.line_x, r.margin.sigma, color, people=people & keep)
        for i in (self.receiver, self.second_last):
            if i is not None:
                c = color if i == self.receiver else (255, 255, 255)
                if boxes:
                    draw.label_box(im, self.boxes[i], c)
                draw.drop(im, self.calibration, self.boxes[i], float(self.positions.x[i]), c)
        return im[:, ::-1].copy() if self.flipped else im


def check(
    rgb: np.ndarray,
    *,
    points: dict[str, tuple[float, float]] | None = None,
    detector: Detector | None = None,
    attack: str = "right",
    team: str | None = None,
    player: int | None = None,
    unseen: int | None = None,
    sigma_px: float = 1.5,
) -> Report:
    """Judges a picture (RGB) that was taken in the moment of the pass.

    points: pixels of named points of the pitch (`pitch.POINTS`), without them the lines are searched for.
    team: the attacking team, "1" or "2" (or the name from a box file), without it the team of the player at the ball.
    player: number of the attacker in question, without it the one closest to the goal line.
    unseen: opponents closer to the goal line than the attacker that are outside the picture or were not found. The
    number does not say who the goalkeeper is, so with it and without it everybody who can be him is tried: each person
    in a third colour, a field player close to the goal line, and somebody who was not found. When they do not give the
    same decision, the answer is `cannot tell`. When they do, the line and the lead are those for a goalkeeper near his
    goal.
    """
    flip = attack == "left"
    h, w = rgb.shape[:2]
    if flip:
        rgb = rgb[:, ::-1].copy()
    if points:
        unknown = set(points) - set(pitch.POINTS)
        if unknown:
            raise CalibrationError(f"unknown points: {', '.join(sorted(unknown))}, `offside points` prints the names")
        uv = np.array([(w - 1 - u if flip else u, v) for u, v in points.values()], float)
        cal = from_points(np.array([pitch.POINTS[k] for k in points]), uv, (w, h), sigma_px)
    else:
        cal, _ = finder.find(rgb)
    boxes = (detector or ColourDetector()).detect(rgb, cal)
    if flip and type(detector).__name__ == "FileDetector":
        boxes = [replace(b, x1=w - b.x2, x2=w - b.x1) for b in boxes]
    return decide(rgb, cal, boxes, team=team, player=player, unseen=unseen, sigma_px=sigma_px, flipped=flip)


def decide(
    rgb: np.ndarray | None,
    cal: Calibration,
    boxes: list[Box],
    *,
    team: str | None = None,
    player: int | None = None,
    unseen: int | None = None,
    sigma_px: float = 1.5,
    flipped: bool = False,
) -> Report:
    pos = locate(cal, boxes, sigma_px)
    people = [i for i, b in enumerate(boxes) if b.label == "player"]
    balls = [i for i, b in enumerate(boxes) if b.label == "ball"]
    ball = max(balls, key=lambda i: boxes[i].score, default=None)
    boxes = list(boxes)
    if any(boxes[i].team is None for i in people):
        if rgb is None:
            raise ValueError("boxes without a team need the picture")
        rest = [i for i in people if boxes[i].team not in ("keeper", "referee")]  # these names from a file stay
        for i, k in zip(rest, split([shirt_colour(rgb, boxes[i]) for i in rest]), strict=True):
            boxes[i] = replace(boxes[i], team=None if k is None else str(k + 1))
    known = any(boxes[i].team == "keeper" for i in people)  # named in a file with boxes
    loose = [i for i in people if boxes[i].team is None]
    if loose and not known:  # the third colour closest to the goal is the goalkeeper, the others are referees
        k = max(loose, key=lambda i: pos.x[i])
        if pos.x[k] > pitch.LENGTH - 25:
            boxes[k] = replace(boxes[k], team="keeper")
    holder = None
    sides = [i for i in people if boxes[i].team not in (None, "keeper", "referee")]
    if ball is not None and sides:
        gap = {i: float(np.hypot(pos.x[i] - pos.x[ball], pos.y[i] - pos.y[ball])) for i in sides}
        near = min(gap, key=gap.get)
        holder = near if gap[near] < 2.0 else None
    if team is None and holder is not None:
        team = boxes[holder].team
    if team is None:
        return Report(cal, boxes, pos, [], [], ball, {}, None, holder, flipped)
    attackers = [i for i in sides if boxes[i].team == team]
    opponents = [i for i in people if boxes[i].team not in (None, team, "referee")]
    if known:
        cases = [(opponents, unseen or 0, False)]
    else:
        field = [i for i in opponents if i not in loose]
        cases = _keepers(cal, pos, field, loose, unseen)
        opponents = field + loose

    def rule(i: int) -> Ruling:
        """Clear only when every possible goalkeeper gives the same decision."""
        every = []
        for who, out, beyond in cases:
            over_ball = None if ball is None else pos.lead(i, ball)
            r = judge([pos.lead(i, j) for j in who], over_ball, pos.lead_over(i), unseen=out, beyond=beyond)
            every.append(r if r.opponent is None else replace(r, opponent=opponents.index(who[r.opponent])))
        if len({r.verdict for r in every}) > 1:
            return Ruling(Verdict.UNKNOWN, KEEPER if unseen is None else STILL)
        usual = every[0]
        same = usual.margin is None or all(r.margin == usual.margin for r in every)
        return usual if same else replace(usual, reason=usual.reason + USUAL)

    rulings = {i: rule(i) for i in attackers if i != holder}
    unclear = [
        i
        for i, b in enumerate(boxes)
        if b.label == "unclear" or (b.label == "player" and b.team is None and 0 < pos.y[i] < pitch.WIDTH)
    ]
    hidden = _reach(cal, boxes, unclear)
    # somebody hidden in a crowd could be the second last opponent and move the line forward
    for i, r in rulings.items():
        line = -np.inf if r.margin is None else pos.x[i] - r.margin.metres
        if r.verdict in (Verdict.OFFSIDE, Verdict.CLOSE) and any(x > line - 1 for x in hidden):
            rulings[i] = replace(r, verdict=Verdict.UNKNOWN, reason=HIDDEN)
    receiver = player if player is not None else max(rulings, key=lambda i: pos.x[i], default=None)
    if player is None and receiver is not None and any(x > pos.x[receiver] for x in hidden):
        rulings[receiver] = replace(rulings[receiver], verdict=Verdict.UNKNOWN, reason=HIDDEN)
    if receiver is not None and receiver not in rulings:
        raise ValueError(f"player {receiver} is not an attacker without the ball, choose one of {sorted(rulings)}")
    return Report(cal, boxes, pos, attackers, opponents, ball, rulings, receiver, holder, flipped)


def _keepers(
    cal: Calibration, pos: Positions, field: list[int], third: list[int], unseen: int | None
) -> list[tuple[list[int], int, bool]]:
    """Who the last men can be: opponents in the picture, how many more were not found, and if those stand closer to the
    goal line than everybody in the picture.

    field: opponents in the shirt of the team. third: people in another colour, each is a goalkeeper or a referee. When
    one of them is close to the goal line and the goal is in the picture or nobody is missing, the others are referees.
    The first one is the usual case, a goalkeeper near his goal.
    """
    third = sorted(third, key=lambda i: -pos.x[i])
    in_goal = [i for i in third if pos.x[i] > pitch.LENGTH - KEEPER_M]
    near = any(pos.x[i] > pitch.LENGTH - KEEPER_M for i in field)
    goal = cal.to_image(np.array([[pitch.LENGTH, y] for y in (24.0, 34.0, 44.0)]))
    visible = bool(((goal > 0) & (goal < np.array(cal.size))).all())
    sure = bool(in_goal) and (visible or unseen == 0)
    more = unseen or 0
    cases = [([*field, i], more, False) for i in (in_goal if sure else third)]
    if unseen != 0:  # the goalkeeper is outside the picture, or in front of the net and not found
        cases.insert(len(cases) if sure else 0, (field, max(more, 1), True))
    if near or (visible and not third and unseen is None) or (unseen == 0 and not sure):
        cases.append((field, more, False))  # his shirt looks like the shirts of his team, or he is behind the attacker
    return cases


def _reach(cal: Calibration, boxes: list[Box], crowd: list[int]) -> list[float]:
    """How close to the goal line somebody in each crowd can be: the one in front stands at the bottom of the box,
    the one at the back has his head at its top."""
    if not crowd:
        return []
    tall = float(np.median([b.y2 - b.y1 for b in boxes if b.label == "player"] or [0]))
    front = np.array([[boxes[u].x2, boxes[u].y2] for u in crowd])
    back = np.array([[boxes[u].x2, min(boxes[u].y2, boxes[u].y1 + tall)] for u in crowd])
    return list(np.maximum(cal.to_pitch(front)[:, 0], cal.to_pitch(back)[:, 0]))
