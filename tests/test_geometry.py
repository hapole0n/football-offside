import numpy as np
import pytest

from offside import pitch
from offside.calibration import CalibrationError, apply, from_lines, from_points, matrix, params
from offside.camera import stand_camera
from offside.figure import COUNTS, Figure
from offside.scene import box_of, random_scene

SIZE = (1920, 1080)


def test_camera_puts_its_target_in_the_middle():
    cam = stand_camera(90, 25)
    np.testing.assert_allclose(cam.project(np.array([90, 32.0, 0])), [960, 540], atol=1e-6)


def test_right_and_up():
    cam = stand_camera(85, 0)
    a, right, up = cam.project(np.array([[85, 32, 0], [86, 32, 0], [85, 32, 1.0]]))
    assert right[0] > a[0]
    assert up[1] < a[1]


def test_measures_of_the_pitch():
    P = pitch.POINTS
    assert np.hypot(*np.subtract(P["arc-top"], P["spot"])) == pytest.approx(9.15)
    assert np.hypot(*np.subtract(P["arc-far"], P["spot"])) == pytest.approx(9.15)
    assert P["box-front-far"][1] - P["box-front-near"][1] == pytest.approx(40.32)
    assert P["post-far"][1] - P["post-near"][1] == pytest.approx(7.32)


@pytest.mark.parametrize("angle", [-40, 0, 33])
def test_exact_points_give_the_exact_homography(angle):
    cam = stand_camera(88, angle)
    w = np.array([pitch.POINTS[k] for k in ("box-goal-far", "box-front-far", "area-front-near", "spot", "arc-near")])
    cal = from_points(w, apply(cam.H, w), SIZE)
    g = np.array([[80.0, 10], [104, 60]])
    np.testing.assert_allclose(cal.to_pitch(cal.to_image(g)), g, atol=1e-9)
    np.testing.assert_allclose(cal.to_image(g), apply(cam.H, g), atol=1e-4)


def test_bad_points_are_refused():
    w = np.array([[105, 0], [105, 20], [105, 40], [105, 68.0]])
    with pytest.raises(CalibrationError):
        from_points(w, apply(stand_camera(88, 10).H, w), SIZE)
    with pytest.raises(CalibrationError, match="four points"):
        from_points(w[:3], w[:3], SIZE)


def test_covariance_agrees_with_repeated_clicks():
    """The predicted spread of a position is the spread that appears when the same points are clicked 400 times."""
    rng, cam = np.random.default_rng(0), stand_camera(88, 15)
    w = np.array(
        [pitch.POINTS[k] for k in ("box-goal-far", "box-front-far", "box-front-near", "area-goal-far", "arc-near")]
    )
    uv, at = apply(cam.H, w), apply(cam.H, np.array([[84.0, 22.0]]))
    xs, sig = [], []
    for _ in range(400):
        cal = from_points(w, uv + rng.normal(0, 1.5, uv.shape), SIZE, 1.5)
        xs.append(cal.to_pitch(at)[0, 0])
        g = [(apply(np.linalg.inv(matrix(cal.h + 1e-6 * e, SIZE)), at)[0, 0] - xs[-1]) / 1e-6 for e in np.eye(8)]
        sig.append(np.sqrt(np.array(g) @ cal.cov @ np.array(g)))
    assert np.std(xs) == pytest.approx(np.median(sig), rel=0.25)


def test_homography_from_pixels_on_lines():
    cam = stand_camera(88, 10)
    L, P = [], []
    for line, pts in (
        ([0, 1, -68], [[60, 68], [100, 68]]),
        ([0, 1, -54.16], [[89, 54.16], [104, 54.16]]),
        ([1, 0, -88.5], [[88.5, 15], [88.5, 53]]),
        ([1, 0, -105], [[105, 10], [105, 66]]),
    ):
        p = np.linspace(*np.array(pts, float), 30)
        P.append(apply(cam.H, p))
        L.append(np.repeat(np.array([line], float), 30, 0))
    start = params(cam.H, SIZE) * 1.01
    cal = from_lines(start, np.concatenate(L), np.concatenate(P), SIZE)
    assert cal.error_px(cam.H, np.array([[85.0, 30], [100, 50]])).max() < 0.01


def test_foremost_point_ignores_arms():
    f = Figure(80, 30, heading=0.0, phase=1.5, stride=0.0, lean=0.0)
    A, B, r = f.parts()
    reach = np.maximum(A[:, 0], B[:, 0]) + r
    assert f.foremost == reach[COUNTS].max()
    assert f.at(91.5).foremost == pytest.approx(91.5)
    assert min((A[:, 2] - r).min(), (B[:, 2] - r).min()) == pytest.approx(0)  # stands on the ground
    assert max((A[:, 2] + r).max(), (B[:, 2] + r).max()) == pytest.approx(f.height, abs=0.01)


def test_box_contains_the_whole_body():
    f, cam = Figure(85, 30, 0.7, 2.0, 0.7), stand_camera(85, 20)
    b = box_of(f, cam)
    uv = cam.project(np.vstack(f.parts()[:2]))
    assert (uv[:, 0] >= b.x1).all()
    assert (uv[:, 0] <= b.x2).all()
    assert (uv[:, 1] <= b.y2).all()


def test_situations_have_the_margin_that_was_asked_for():
    rng = np.random.default_rng(1)
    for m in (-1.2, -0.05, 0.05, 1.2):
        s = random_scene(rng, m)
        assert s.truth.margin.metres == pytest.approx(m)
        assert s.truth.verdict.value == ("offside" if m > 0 else "onside")
