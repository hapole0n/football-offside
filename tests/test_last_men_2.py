"""The line and the lead when it is not certain who the goalkeeper is, and the option --unseen."""

import json
from types import SimpleNamespace

import pytest

from offside import draw
from offside.camera import stand_camera
from offside.check import check
from offside.detect import FileDetector
from offside.figure import Figure
from offside.rule import Verdict
from offside.scene import Scene, box_of


def situation(defenders, attacker, keeper, referee):
    """x of the three field defenders, of the attacker in question, of the goalkeeper; x and y of the referee."""
    places = enumerate(zip(defenders, (42, 20, 50), strict=True))
    d = [Figure(0, y, 0.3 + i, 1 + i, 0.4, team="blue").at(x) for i, (x, y) in places]
    d.append(Figure(0, 36, 3, team="keeper").at(keeper))
    a = [Figure(0, 28, 0, 1, 0.5).at(attacker), Figure(0, 56, 0, 2, 0.5).at(74), Figure(0, 14, 0, 3, 0.5).at(70)]
    return Scene(a, d, (70.8, 14), others=[Figure(0, referee[1], 0, 1, 0.4, team="referee").at(referee[0])])


def picture(scene, near, angle, view_m=34, ahead=-2.5):
    return draw.frame(scene, stand_camera(near, angle, size=(1280, 720), view_m=view_m, ahead=ahead))


@pytest.mark.parametrize(("attacker", "angle"), [(79.2, 5), (78.6, 12)])
def test_the_lead_is_exact_or_not_given_as_exact(attacker, angle):
    """The goalkeeper is outside the picture, the referee is in it. The attacker is behind both of the last defenders,
    so the answer is clear, but the line goes through the last one, not through the one before him."""
    scene = situation((85, 81, 77.5), attacker, 103.5, (76, 62))
    r = check(picture(scene, 82, angle, view_m=34 if angle == 5 else 35, ahead=-2))
    assert r.ruling.verdict is Verdict.ONSIDE
    error = abs(r.ruling.margin.metres - scene.truth.margin.metres)
    assert error < 1.5 * 1.96 * r.ruling.margin.sigma or r.line_x is None


@pytest.mark.parametrize(
    ("scene", "near", "ahead", "unseen"),
    [
        pytest.param(
            situation((85, 81, 79), 86.5, 103.5, (88.5, 60)),
            85,
            -2.5,
            1,
            id="goalkeeper outside, referee in front of the last defender",
        ),
        pytest.param(
            situation((86, 79, 77), 80.7, 75, (82.5, 34)),
            84,
            -3,
            0,
            id="goalkeeper has come out, referee between the last defenders",
        ),
    ],
)
def test_the_true_number_for_unseen_does_not_give_a_clear_wrong_decision(scene, near, ahead, unseen):
    r = check(picture(scene, near, 5, ahead=ahead), unseen=unseen)
    assert r.ruling.verdict in (scene.truth.verdict, Verdict.CLOSE, Verdict.UNKNOWN)


def defender_outside(field, attacker, keeper, outside, near, view_m, ahead):
    """The goalkeeper is in the picture, a defender who is closer to the goal line is not."""
    d = [Figure(0, y, 0.3 + i, 1 + i, 0.4, team="blue").at(x) for i, (x, y) in enumerate(field)]
    d += [Figure(0, 1, 0, 1, 0.4, team="blue").at(outside), Figure(0, 35, 3, team="keeper").at(keeper)]
    a = [Figure(0, 29, 0, 1, 0.5).at(attacker), Figure(0, 57, 0, 2, 0.5).at(77), Figure(0, 22, 0, 3, 0.5).at(74)]
    cam = stand_camera(near, 6, size=(1280, 720), view_m=view_m, ahead=ahead, target_y=36)
    scene = Scene(a, d, (75, 22))
    assert box_of(d[-2], cam).y1 > 720
    assert box_of(d[-1], cam).x2 < 1280
    return scene, draw.frame(scene, cam)


def test_a_goalkeeper_in_the_picture_counts_next_to_the_unseen_ones():
    """Two are closer to the goal line, one of them is not in the picture. From the colour alone the other one could be
    a referee. With the name of the goalkeeper the decision is known, the place of the missing one is not."""
    scene, im = defender_outside([(85, 42), (81, 14), (79, 50)], 86.5, 102, 89, 86, 44, 4)
    found = check(im, unseen=1)
    assert found.ruling.verdict is Verdict.UNKNOWN
    assert sum(b.team == "keeper" for b in found.boxes) == 1
    r = check(im, unseen=1, detector=SimpleNamespace(detect=lambda rgb, cal: found.boxes))
    assert r.ruling.verdict is scene.truth.verdict is Verdict.ONSIDE
    assert r.ruling.margin is None
    assert r.line_x is None
    assert r.as_dict()["margin_cm"] is None


def test_the_number_does_not_say_who_the_goalkeeper_is():
    """He came out 17 m and is still the last one in the picture, so he looks like a referee there."""
    scene, im = defender_outside([(82, 42), (79, 14), (76.5, 48)], 84, 88, 97, 84, 36, 0)
    r = check(im, unseen=1)
    assert scene.truth.verdict is Verdict.ONSIDE
    assert r.ruling.verdict is Verdict.UNKNOWN
    assert "--boxes" in r.ruling.reason


@pytest.mark.parametrize("name", ["referee", None])
def test_a_name_in_a_file_with_boxes_is_enough(tmp_path, name):
    """The goalkeeper is outside the picture. The referee stands between the last two defenders, the attacker in front
    of him: if he were the goalkeeper, it would be offside. His name is the only one in the file."""
    scene = situation((85, 80, 77.5), 83.5, 103.5, (82, 60))
    cam = stand_camera(85, 5, size=(1280, 720), view_m=34, ahead=-2.5)
    people = [*scene.players[:-1], *scene.others]
    rows = [{"box": list(map(float, box_of(f, cam).array))} for f in people]
    rows[-1]["team"] = name
    u, v = cam.project([[*scene.ball, 0.11]])[0]
    rows.append({"box": [u - 4, v - 4, u + 4, v + 4], "label": "ball"})
    (tmp_path / "boxes.json").write_text(json.dumps(rows))
    r = check(draw.frame(scene, cam), detector=FileDetector(tmp_path / "boxes.json"))
    assert r.ruling.verdict is (scene.truth.verdict if name else Verdict.UNKNOWN)
