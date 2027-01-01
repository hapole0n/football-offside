"""A goalkeeper who was not found, while a referee stands within 11 m of a goal line that is in the picture."""

from dataclasses import replace

import numpy as np
import pytest

from offside.calibration import from_points
from offside.camera import stand_camera
from offside.check import decide
from offside.figure import Figure
from offside.pitch import POINTS
from offside.rule import Verdict
from offside.scene import Scene, ball_box, box_of

MARKS = ["box-front-far", "box-front-near", "area-front-far", "area-front-near", "arc-far", "arc-near"]
CLEAR = (Verdict.OFFSIDE, Verdict.ONSIDE)


def judged(monkeypatch, field, attacker, keeper, referee, unseen):
    """Exact boxes of everybody but the goalkeeper, without names. Returns the ruling and the true verdict."""
    d = [Figure(0, y, 0.3 + i, 1 + i, 0.4, team="blue").at(x) for i, (x, y) in enumerate(field)]
    d.append(Figure(0, 36, 3, team="keeper").at(keeper))
    a = [Figure(0, 28, 0, 1, 0.5).at(attacker), Figure(0, 56, 0, 2, 0.5).at(attacker - 7)]
    a.append(Figure(0, 14, 0, 3, 0.5).at(attacker - 10))
    scene = Scene(a, d, (attacker - 9.3, 14), others=[Figure(0, referee[1], 0, 1, 0.4, team="referee").at(referee[0])])
    cam = stand_camera(attacker, 5, size=(1280, 720), view_m=46, ahead=4)
    w = np.array([POINTS[k] for k in MARKS])
    cal = from_points(w, cam.project(np.column_stack([w, np.zeros(len(w))])), cam.size, 0.5)
    people = [*a, *d[:-1], *scene.others]
    boxes = [replace(box_of(f, cam), team=None) for f in people]
    group = {b.x1: {"gold": 0, "blue": 1}.get(f.team) for b, f in zip(boxes, people, strict=True)}
    monkeypatch.setattr("offside.check.shirt_colour", lambda rgb, b: group[b.x1])
    monkeypatch.setattr("offside.check.split", lambda groups: groups)
    boxes.append(ball_box(scene.ball, cam))
    return decide(np.zeros((1, 1, 3), np.uint8), cal, boxes, unseen=unseen).ruling, scene.truth.verdict


@pytest.mark.parametrize(
    ("field", "attacker", "keeper", "referee", "unseen"),
    [
        pytest.param([(87, 42), (84, 20), (82, 50)], 88.5, 104, (95.5, 52), 1, id="he is the unseen one"),
        pytest.param([(101, 42), (94, 20), (92, 50)], 98, 103.5, (95.5, 52), None, id="nothing is said about him"),
        pytest.param([(86, 42), (79, 20), (77, 50)], 80.7, 75, (84, 34), 0, id="he has come out, nobody is missing"),
    ],
)
def test_a_goalkeeper_who_was_not_found_gives_no_clear_wrong_decision(
    monkeypatch, field, attacker, keeper, referee, unseen
):
    ruling, truth = judged(monkeypatch, field, attacker, keeper, referee, unseen)
    assert truth in CLEAR
    assert ruling.verdict in (truth, Verdict.CLOSE, Verdict.UNKNOWN)


def test_a_note_about_the_lead_needs_a_lead(monkeypatch):
    """Two in the field shirt are in front, one more is missing: the decision is clear, no centimetres, no note."""
    ruling, truth = judged(monkeypatch, [(92, 42), (91, 20), (82, 50)], 88.5, 104, (95.5, 52), 1)
    assert ruling.verdict is truth is Verdict.ONSIDE
    assert ruling.margin is None
    assert "the lead is" not in ruling.reason
