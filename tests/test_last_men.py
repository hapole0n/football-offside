"""Who the last men are: ordinary pictures on which an earlier state of this version gave a clear wrong decision."""

import numpy as np
import pytest

from offside import draw
from offside.camera import stand_camera
from offside.check import check
from offside.figure import Figure
from offside.rule import Verdict
from offside.scene import Scene, box_of, random_scene
from offside.study import view


def situation(last, second, keeper, others=()):
    """The attacker is 1.5 m behind the last defender and in front of the one before him."""
    d = [Figure(0, 42, 0.3, 1, 0.4, team="blue").at(last), Figure(0, 20, 2, 2, 0.4, team="blue").at(last - second)]
    d += [Figure(0, 50, 1, 0, 0.5, team="blue").at(last - second - 1.5), Figure(0, 34, 3, team="keeper").at(keeper)]
    a = [Figure(0, 30, 0, 1, 0.6).at(last - 1.5), Figure(0, 55, 0, 4, 0.5).at(last - 8)]
    a.append(Figure(0, 14, 0, 2, 0.4).at(last - 12))
    return Scene(a, d, (last - 11.2, 14), others=list(others))


REFEREE = Figure(0, 36, 0, 1, 0.4, team="referee").at(81)


@pytest.mark.parametrize(
    ("scene", "angle", "ahead", "view_m"),
    [
        pytest.param(situation(88.4, 3, 103), 0, -3, 36, id="last defender on the line of the penalty area"),
        pytest.param(situation(85, 3, 103, [REFEREE]), 5, -3, 34, id="referee in the picture, goalkeeper outside"),
        pytest.param(situation(96, 3, 104), 5, -13, 36, id="defender 9 m from the goal line, goalkeeper outside"),
        pytest.param(situation(85, 4, 76), 5, -3, 36, id="goalkeeper has come out, 29 m from his goal line"),
    ],
)
def test_no_clear_wrong_decision(scene, angle, ahead, view_m):
    last = scene.defenders[0].foremost
    im = draw.frame(scene, stand_camera(last, angle, size=(1280, 720), view_m=view_m, ahead=ahead))
    assert check(im).ruling.verdict in (scene.truth.verdict, Verdict.CLOSE, Verdict.UNKNOWN)


def last_defender_on_the_line():
    """Picture, report, and the true box of the last defender, whose white shorts are in front of a painted line."""
    scene, cam = situation(88.4, 3, 103), stand_camera(88.4, 0, size=(1280, 720), view_m=36, ahead=-3)
    return draw.frame(scene, cam), box_of(scene.defenders[0], cam).array


def test_white_shorts_on_a_painted_line_do_not_split_the_player():
    im, true = last_defender_on_the_line()
    players = np.array([b.array for b in check(im).boxes if b.label == "player"])
    assert np.abs(players - true).max(1).min() < 5


def test_half_a_player_counts_as_somebody_hidden():
    """His lower half is covered with grass, so his place is not known."""
    im, true = last_defender_on_the_line()
    x1, y1, x2, y2 = true.astype(int)
    im[(y1 + y2) // 2 : y2 + 4, x1 - 4 : x2 + 5] = im[y2, x1 - 12]
    report = check(im)
    assert [b.label for b in report.boxes].count("unclear") == 1
    assert report.ruling.verdict is Verdict.UNKNOWN


def test_a_goalkeeper_in_front_of_the_net_is_not_forgotten():
    """The 175th situation of this seed: he is in the picture, but the detector does not see him."""
    rng = np.random.default_rng(4242)
    for _ in range(175):
        scene = random_scene(rng, float(rng.uniform(-1.5, 1.5)))
        cam = view(scene, float(rng.uniform(-30, 30)), rng, float(rng.uniform(36, 50)), (1280, 720))
    assert check(draw.frame(scene, cam)).ruling.verdict in (scene.truth.verdict, Verdict.CLOSE, Verdict.UNKNOWN)


@pytest.mark.parametrize(("lead", "expected"), [(0.8, Verdict.OFFSIDE), (-0.8, Verdict.ONSIDE)])
def test_a_referee_behind_the_play_does_not_block_a_clear_decision(lead, expected):
    """The goal and the goalkeeper are in the picture, so nobody else can be the last man."""
    scene = situation(86, 2, 102, [Figure(0, 36, 0, 1, 0.4, team="referee").at(76)])
    scene.attackers[0] = Figure(0, 30, 0, 1, 0.6).at(86 + lead)
    im = draw.frame(scene, stand_camera(86, 12, size=(1280, 720), view_m=42, ahead=3))
    report = check(im)
    assert report.ruling.verdict is expected
    assert sum(b.team is None for b in report.boxes if b.label == "player") == 1  # the referee
