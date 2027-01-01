"""The numbers in the README come from results.json. A small run here has to agree with it."""

import json
from pathlib import Path

import numpy as np
import pytest

from offside import measure, study
from offside.scene import add_referee, random_scene

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def results():
    return json.loads((ROOT / "results.json").read_text())


def test_constants_are_the_fitted_ones(results):
    np.testing.assert_allclose(measure.BIAS, results["body"]["bias"], atol=6e-4)
    np.testing.assert_allclose(measure.SIGMA, results["body"]["spread"], atol=6e-4)


def test_small_run_agrees(results):
    d = study.decisions(250, 77, ROOT)
    big = results["decisions"]
    assert d["error"]["median_cm"] == pytest.approx(big["error"]["median_cm"], rel=0.25)
    assert d["this_version"]["right"] == pytest.approx(big["this_version"]["right"], abs=0.09)
    assert d["this_version"]["wrong"] <= 0.02
    assert d["first_version"]["wrong"] > 0.2


def test_the_band_holds_what_it_promises(results):
    d = study.sweep(150, 78, [10], [2.0])[0]
    assert d["covered_by_95_percent_band"] > 0.88
    assert all(r["covered_by_95_percent_band"] > 0.88 for r in results["angle"])


def test_without_noise_the_body_is_the_only_error():
    d = study.sweep(60, 79, [0], [0.0], click_px=0.0)[0]
    assert d["p95_cm"] < 30


def test_the_limit_behind_a_small_count():
    """Known answers: 1 - 0.05 ** (1 / n) for none, tables of Clopper and Pearson for one of 100 (one-sided)."""
    assert study.upper_limit(0, 71) == pytest.approx(1 - 0.05 ** (1 / 71), abs=1e-6)
    assert study.upper_limit(1, 100) == pytest.approx(0.0466, abs=1e-4)
    assert study.upper_limit(3, 3) == 1
    assert study.upper_limit(0, 87, 0.975) == pytest.approx(1 - 0.025 ** (1 / 87), abs=1e-6)  # end of the two-sided one


def test_the_lead_of_a_clear_answer_belongs_to_the_right_defender():
    """A defender near the goal line could be the goalkeeper too. The answer is clear, but the lead must not be his."""
    row = study.judged(529, 61)
    assert row["kind"] == "right"
    assert abs(row["lead_cm"] - row["true_cm"]) <= row["error_cm"] < 40


def test_the_referee_does_not_change_the_situation():
    a, b = np.random.default_rng(8), np.random.default_rng(8)
    plain, judged = random_scene(a, 0.5), add_referee(random_scene(b, 0.5), np.random.default_rng(1))
    assert (plain.players, plain.ball, plain.truth) == (judged.players, judged.ball, judged.truth)
    assert a.random() == b.random()
    assert [f.team for f in judged.others] == ["referee"]


def test_pictures_are_counted(results):
    """The first pictures of the measurement: every one in one group, no clear wrong decision."""
    d = study.pictures(6, results["pictures"]["seed"])
    assert sum(d["decisions"].values()) == d["pictures"] == 6
    assert d["clear"] == d["decisions"]["right"] + d["decisions"]["wrong"]
    assert d["decisions"]["wrong"] == sum(i < 6 for i in results["pictures"]["wrong_pictures"])
