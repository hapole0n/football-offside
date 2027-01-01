"""Law 11 on numbers, without pictures."""

import pytest

from offside.rule import Lead, Verdict, judge

FAR = Lead(30.0)  # over the halfway line


def leads(*metres, sigma=0.0):
    return [Lead(m, sigma) for m in metres]


@pytest.mark.parametrize(
    ("opponents", "ball", "expected"),
    [
        ([0.3, -9, 4, 5], 8, Verdict.OFFSIDE),
        ([-0.3, -9, 4, 5], 8, Verdict.ONSIDE),
        ([0.0, -9, 4, 5], 8, Verdict.ONSIDE),  # level is not offside
        ([2, 1, 4, 5], 8, Verdict.OFFSIDE),  # past the goalkeeper too
        ([0.3, -9, 4, 5], -1, Verdict.ONSIDE),  # behind the ball
        ([0.3, -9, 4, 5], 0.0, Verdict.ONSIDE),  # level with the ball
    ],
)
def test_exact_positions(opponents, ball, expected):
    assert judge(leads(*opponents), Lead(ball), FAR).verdict is expected


def test_goalkeeper_out_of_his_goal():
    """The second last opponent may be the goalkeeper: here a defender is on the goal line."""
    r = judge(leads(-10, 1.5, 6), Lead(20), FAR)
    assert r.verdict is Verdict.OFFSIDE
    assert r.opponent == 1


def test_own_half_is_never_offside():
    r = judge(leads(5, 6), Lead(4), Lead(-0.1))
    assert r.verdict is Verdict.ONSIDE
    assert r.line == "halfway line"


def test_the_line_is_the_ball_when_it_is_ahead_of_the_defenders():
    r = judge(leads(-9, 3, 5), Lead(0.4), FAR)
    assert r.verdict is Verdict.OFFSIDE
    assert r.line == "ball"
    assert r.margin.metres == 0.4


def test_missing_ball_is_admitted_only_when_it_matters():
    assert judge(leads(-9, 3), None, FAR).verdict is Verdict.UNKNOWN
    assert judge(leads(-9, -3), None, FAR).verdict is Verdict.ONSIDE


def test_goalkeeper_outside_the_picture():
    assert judge(leads(1.0, 4), Lead(9), FAR, unseen=1).verdict is Verdict.OFFSIDE
    assert judge(leads(-1.0, 4), Lead(9), FAR, unseen=1).verdict is Verdict.ONSIDE
    assert judge(leads(1.0), Lead(9), FAR).verdict is Verdict.UNKNOWN  # one opponent, nobody said that there is another
    assert judge([], Lead(9), FAR, unseen=2).verdict is Verdict.ONSIDE


def test_no_lead_over_somebody_whose_place_is_not_known():
    """One is closer to the goal line and not in the picture, but perhaps not as close as the goalkeeper in it."""
    near_goal = judge(leads(-1.0, 4), Lead(9), FAR, unseen=1)
    somewhere = judge(leads(-1.0, 4), Lead(9), FAR, unseen=1, beyond=False)
    assert near_goal.margin.metres == -1.0
    assert somewhere.verdict is Verdict.ONSIDE
    assert somewhere.margin is None
    assert somewhere.opponent is None
    assert judge(leads(1.0, 4), Lead(9), FAR, unseen=1, beyond=False).margin.metres == 1.0


def test_small_lead_is_close():
    r = judge([Lead(0.2, 0.15), Lead(-9, 0.15), Lead(5, 0.15)], Lead(9, 0.1), Lead(30, 0.1))
    assert r.verdict is Verdict.CLOSE
    assert judge([Lead(0.4, 0.15), Lead(-9, 0.15)], Lead(9, 0.1), Lead(30, 0.1)).verdict is Verdict.OFFSIDE


def test_two_defenders_on_the_line_both_count():
    """It is not certain which one is second last, and with one of them the lead is too small."""
    r = judge([Lead(0.35, 0.15), Lead(0.20, 0.15), Lead(-9, 0.15)], Lead(9, 0.1), Lead(30, 0.1))
    assert r.verdict is Verdict.CLOSE
