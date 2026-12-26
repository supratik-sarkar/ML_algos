"""Against scikit-learn, and against what the theory promises."""

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from classical_ml.uncertainty import (
    brier,
    calibration_error,
    conformal_width,
    coverage,
    isotonic,
    platt,
    track,
)

rng = np.random.default_rng(0)
SCORE = rng.normal(size=400)
Y = (rng.random(400) < 1 / (1 + np.exp(-3 * SCORE + 1))).astype(int)
NEW = np.linspace(-4, 4, 81)


@pytest.mark.parametrize("score", [SCORE, SCORE.round(1)], ids=["all different", "many equal"])
def test_isotonic_equals_scikit_learn(score: np.ndarray) -> None:
    theirs = IsotonicRegression(out_of_bounds="clip").fit(score, Y)
    np.testing.assert_allclose(isotonic(score, Y)(NEW), theirs.predict(NEW), atol=1e-12)


@pytest.mark.filterwarnings(
    "ignore:.C. was deprecated:FutureWarning"
)  # its new name is not in older versions
def test_platt_equals_scikit_learn() -> None:
    theirs = LogisticRegression(C=1e6, tol=1e-10, max_iter=1000).fit(SCORE[:, None], Y)
    np.testing.assert_allclose(platt(SCORE, Y)(NEW), theirs.predict_proba(NEW[:, None])[:, 1], atol=1e-5)


@pytest.mark.parametrize("draw", [rng.normal, rng.standard_cauchy, rng.exponential])
def test_a_conformal_band_holds_its_promise_for_any_shape_of_error(draw) -> None:
    """With 99 known errors, exactly 90% on average: the 90th of 99 splits a line into 100 equal chances."""
    inside = [coverage(draw(size=50), np.zeros(50), conformal_width(draw(size=99), 0.9)) for _ in range(2000)]
    assert abs(np.mean(inside) - 0.9) < 0.005


def test_tracking_holds_even_when_the_errors_grow() -> None:
    errors = rng.normal(size=4000) * np.linspace(1, 5, 4000)
    widths = track(errors, 0.9, start=1.6)
    assert abs(coverage(errors, np.zeros(4000), widths) - 0.9) < 0.005
    assert coverage(errors, np.zeros(4000), conformal_width(errors[:200], 0.9)) < 0.6


def test_too_few_errors_give_no_promise() -> None:
    assert conformal_width(np.arange(8.0), 0.9) == np.inf
    assert conformal_width(np.arange(9.0), 0.9) == 8


def test_calibration_error() -> None:
    honest = rng.random(100_000)
    happened = (rng.random(100_000) < honest).astype(int)
    assert calibration_error(honest, happened) < 0.01
    assert calibration_error(np.array([0.95, 0.95]), np.array([1, 0])) == pytest.approx(0.45)
    assert brier(np.array([0.5, 1.0]), np.array([1, 1])) == 0.125
