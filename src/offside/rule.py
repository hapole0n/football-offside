"""Law 11, the position of a player, as plain logic on numbers. No pictures here.

A player is in an offside position when a part of the head, body or feet is in the opponents' half and closer to the
goal line than both the ball and the second last opponent. Level is not offside. Arms do not count.
The program looks at one moment, so it does not judge the pass itself, the goal kick, the throw-in or whether the player
takes part.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

#: 1.96 standard deviations: a wrong clear decision is expected at most in 2.5 % of the cases exactly on the line.
CLEAR = 1.96


class Verdict(StrEnum):
    OFFSIDE = "offside"
    CLOSE = "close"
    ONSIDE = "onside"
    UNKNOWN = "cannot tell"


@dataclass(frozen=True)
class Lead:
    """How far the attacker is ahead of something, in metres (negative: behind it), and how exactly that is known."""

    metres: float
    sigma: float = 0.0

    def ahead(self, k: float = CLEAR) -> bool:
        return self.metres > k * self.sigma

    def not_ahead(self, k: float = CLEAR) -> bool:
        return self.metres <= -k * self.sigma


@dataclass(frozen=True)
class Ruling:
    verdict: Verdict
    reason: str
    #: Lead over the offside line, None when the line is not known.
    margin: Lead | None = None
    #: What makes the line: "second last opponent", "ball" or "halfway line".
    line: str | None = None
    #: Index in the list of opponents when the second last opponent makes the line.
    opponent: int | None = None


def judge(
    over_opponents: Sequence[Lead],
    over_ball: Lead | None,
    over_halfway: Lead,
    *,
    unseen: int = 0,
    beyond: bool = True,
    k: float = CLEAR,
) -> Ruling:
    """Decides about one attacker.

    over_opponents: lead over every opponent in the picture, the goalkeeper too.
    over_ball: None when the ball was not found.
    unseen: opponents closer to the goal line than the attacker that are outside the picture or were not found.
    beyond: they are closer to it than everybody in the picture too (often 1, a goalkeeper near his goal). Otherwise
    nobody knows where the second last opponent of an attacker behind him stands, so no lead is given.
    """
    order = sorted(range(len(over_opponents)), key=lambda i: over_opponents[i].metres)
    rank = 1 - unseen  # who is second last among those that are in the picture
    second = order[rank] if 0 <= rank < len(order) else None

    if over_halfway.not_ahead(k):
        return Ruling(Verdict.ONSIDE, "in the own half", over_halfway, "halfway line")
    if over_ball is not None and over_ball.not_ahead(k):
        return Ruling(Verdict.ONSIDE, "behind the ball or level with it", over_ball, "ball")
    if sum(o.not_ahead(k) for o in over_opponents) + unseen >= 2:
        if unseen and not beyond:
            second = None
        lead = None if second is None else over_opponents[second]
        return Ruling(
            Verdict.ONSIDE, "two opponents are closer to the goal line or level", lead, "second last opponent", second
        )
    if second is None:
        return Ruling(Verdict.UNKNOWN, "fewer than two opponents found, the line is not known")

    known = [(over_opponents[second], "second last opponent", second), (over_halfway, "halfway line", None)]
    if over_ball is not None:
        known.append((over_ball, "ball", None))
    margin, line, who = min(known, key=lambda t: t[0].metres)
    if over_ball is None and margin.ahead(k):
        return Ruling(
            Verdict.UNKNOWN, "ahead of the second last opponent, but the ball was not found", margin, line, who
        )
    past = sum(not o.ahead(k) for o in over_opponents) + unseen <= 1
    if past and over_halfway.ahead(k) and over_ball is not None and over_ball.ahead(k):
        return Ruling(
            Verdict.OFFSIDE, "closer to the goal line than the ball and the second last opponent", margin, line, who
        )
    return Ruling(Verdict.CLOSE, "the lead is smaller than the error of the measurement", margin, line, who)
