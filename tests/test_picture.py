"""From pixels to the decision, on pictures drawn here."""

import json

import numpy as np
import pytest

from offside import cli, draw, finder, study
from offside.calibration import CalibrationError
from offside.camera import stand_camera
from offside.check import check, decide
from offside.detect import FileDetector, OnnxDetector, decode_yolo
from offside.figure import Figure
from offside.pitch import POINTS
from offside.rule import Verdict
from offside.scene import Box, Scene
from offside.teams import split


def scene(margin):
    """Nobody hides anybody."""
    d = [Figure(0, 40, 0.3, 1, 0.4, team="blue").at(86), Figure(0, 22, 2, 2, 0.4, team="blue").at(84)]
    d += [Figure(0, 50, 1, 0, 0.5, team="blue").at(82), Figure(0, 33, 3, team="keeper").at(102)]
    a = [Figure(0, 30, 0, 1, 0.6).at(86 + margin), Figure(0, 45, 0, 4, 0.5).at(79), Figure(0, 26, 0, 2, 0.4).at(74)]
    return Scene(a, d, (74.8, 26))


CAM = stand_camera(86, 12, size=(1280, 720), view_m=42, ahead=3)


@pytest.fixture(scope="module")
def picture():
    return draw.frame(scene(0.8), CAM)


def test_lines_are_found_without_clicks(picture):
    cal, used = finder.find(picture)
    ground = np.array([[86.0, y] for y in range(15, 55, 5)])
    assert cal.error_px(CAM.H, ground).max() < 3
    assert len(used) >= 4


def test_a_picture_without_a_pitch_is_refused():
    noise = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    for im in (noise, np.full((360, 640, 3), (50, 130, 60), np.uint8)):
        with pytest.raises(CalibrationError):
            finder.find(im)


@pytest.mark.parametrize(
    ("margin", "expected"), [(0.8, Verdict.OFFSIDE), (-0.8, Verdict.ONSIDE), (0.03, Verdict.CLOSE)]
)
def test_whole_way(margin, expected):
    s = scene(margin)
    r = check(draw.frame(s, CAM))
    assert r.ruling.verdict is expected
    assert r.ruling.margin.metres == pytest.approx(margin, abs=0.3)
    assert sum(b.label == "player" for b in r.boxes) == 7
    assert r.boxes[r.holder].team == r.boxes[r.receiver].team


def test_attack_to_the_left_is_the_mirror_image(picture):
    a, b = check(picture), check(picture[:, ::-1].copy(), attack="left")
    assert b.ruling.verdict is a.ruling.verdict
    assert b.ruling.margin.metres == pytest.approx(a.ruling.margin.metres, abs=0.02)
    assert b.picture(picture[:, ::-1].copy()).shape == picture.shape


def test_hidden_players_are_admitted():
    """The attacker in question stands exactly behind a defender: no clear decision about somebody else."""
    s = scene(0.8)
    s.defenders[1] = Figure(0, 28.6, 2, 2, 0.4, team="blue").at(86.4)
    r = check(draw.frame(s, CAM))
    assert r.ruling.verdict is Verdict.UNKNOWN
    assert "hide" in r.ruling.reason


def test_a_crowd_can_hide_somebody_at_its_back():
    """The one at the back is the second last opponent, the bottom of the common box is far behind him."""
    cam = stand_camera(77, 25, size=(1280, 720), view_m=45, ahead=3)
    cal = study.clicked(cam, np.random.default_rng(0), 0.0)
    s = scene(0.8)
    s.attackers = [f.at(f.foremost - 9) for f in s.attackers]
    s.defenders = [
        Figure(0, 54, team="blue").at(79),
        *(f.at(f.foremost - 11) for f in s.defenders[1:3]),
        s.defenders[3],
    ]
    s.ball = (s.attackers[2].foremost + 0.5, 26)
    boxes = study.detected(s, cam, np.random.default_rng(0), 0.0)
    far, near = boxes[3], boxes[5]
    crowd = Box(min(far.x1, near.x1), far.y1, max(far.x2, near.x2), near.y2, "unclear")
    rest = [b for b in boxes if b not in (far, near)]
    assert decide(None, cal, rest, team="gold", player=None).ruling.verdict is Verdict.OFFSIDE
    assert decide(None, cal, [*rest, crowd], team="gold", player=None).ruling.verdict is Verdict.UNKNOWN


def test_command_line(picture, tmp_path, capsys):
    p = tmp_path / "a.png"
    cli.write(p, picture)
    assert cli.main(["check", str(p), "--json", "--out", str(tmp_path / "b.png")]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["decision"] == "offside"
    assert not np.array_equal(cli.read(str(tmp_path / "b.png")), picture)
    names = ("box-goal-far", "box-front-far", "area-front-near", "arc-near", "box-front-near")
    uv = CAM.project(np.array([[*POINTS[n], 0] for n in names]))
    pts = [f"{n}={u:.1f},{v:.1f}" for n, (u, v) in zip(names, uv, strict=True)]
    assert cli.main(["check", str(p), "--points", *pts, "--json"]) == 0
    e = json.loads(capsys.readouterr().out)
    assert e["calibration"]["source"] == "points"
    assert e["margin_cm"] == pytest.approx(d["margin_cm"], abs=12)
    assert cli.main(["check", str(p), "--points", "nowhere=1,2"]) == 2


def test_boxes_from_a_file(tmp_path, picture):
    s = scene(0.8)
    rows = [
        {"box": list(map(float, b.array)), "label": b.label, "team": b.team}
        for b in study.detected(s, CAM, np.random.default_rng(0), 0.0)
    ]
    f = tmp_path / "boxes.json"
    f.write_text(json.dumps(rows))
    assert check(picture, detector=FileDetector(f)).ruling.verdict is Verdict.OFFSIDE


def test_yolo_output_is_decoded():
    raw = np.zeros((1, 84, 6), np.float32)
    raw[0, :4, 0] = raw[0, :4, 1] = [320, 200, 40, 100]
    raw[0, 0, 1] += 2  # the same person twice
    raw[0, 4, :2] = 0.9, 0.8
    raw[0, :4, 2], raw[0, 4 + 32, 2] = [100, 300, 10, 10], 0.6
    raw[0, :4, 3], raw[0, 4 + 2, 3] = [500, 300, 90, 40], 0.9  # a car
    out = decode_yolo(np.pad(raw, ((0, 0), (0, 0), (0, 200))), 0.5, (0, 140))
    assert [b.label for b in out] == ["player", "ball"]
    np.testing.assert_allclose(out[0].array, [600, 20, 680, 220])


def test_onnx_model_is_run_and_its_boxes_come_back_to_the_picture(tmp_path):
    """This model always answers with one person: the test is about size and padding, not about YOLO."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h, t = onnx.helper, onnx.TensorProto
    out = np.zeros((1, 84, 100), np.float32)
    out[0, :4, 0], out[0, 4, 0] = [320, 320, 32, 64], 0.9
    nodes = [
        h.make_node("ReduceMean", ["images"], ["m"], keepdims=0),
        h.make_node("Mul", ["m", "zero"], ["z"]),
        h.make_node("Add", ["boxes", "z"], ["output0"]),
    ]
    graph = h.make_graph(
        nodes,
        "one_person",
        [h.make_tensor_value_info("images", t.FLOAT, [1, 3, 640, 640])],
        [h.make_tensor_value_info("output0", t.FLOAT, [1, 84, 100])],
        [onnx.numpy_helper.from_array(out, "boxes"), onnx.numpy_helper.from_array(np.zeros((), np.float32), "zero")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, tmp_path / "m.onnx")
    boxes = OnnxDetector(tmp_path / "m.onnx").detect(np.zeros((720, 1280, 3), np.uint8), None)
    assert len(boxes) == 1
    np.testing.assert_allclose(boxes[0].array, [608, 296, 672, 424])


def test_shirts():
    gold, blue, pink = np.array([78.0, 12, 75]), np.array([32.0, 40, -70]), np.array([55.0, 65, -8])
    assert split([gold, blue, gold + 5, pink, blue - 4, gold - 3, None]) == [0, 1, 0, None, 1, 0, None]


def test_error_band_grows_with_the_angle():
    rng = np.random.default_rng(0)
    s = scene(0.5)
    sig = []
    for a in (0, 45):
        cam = stand_camera(86, a, size=study.SIZE)
        cal = study.clicked(cam, rng, 1.5)
        sig.append(decide(None, cal, study.detected(s, cam, rng, 1.0), team="gold", unseen=0).ruling.margin.sigma)
    assert sig[1] > 1.3 * sig[0]
