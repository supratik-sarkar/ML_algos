"""Reference: scikit-learn 1.x and plain refitting."""

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge as Reference

from classical_ml.linear import Ridge, r_squared


@pytest.fixture(scope="module")
def data():
    return load_diabetes(return_X_y=True, scaled=False)


@pytest.mark.parametrize("penalty", [0.0, 0.1, 10.0, 1e4])
def test_same_weights_as_scikit_learn(data, penalty):
    x, y = data
    ours, theirs = Ridge(penalty).fit(x, y), Reference(alpha=penalty, solver="svd").fit(x, y)
    np.testing.assert_allclose(ours.weights, theirs.coef_, rtol=1e-8)
    assert ours.intercept == pytest.approx(theirs.intercept_, rel=1e-8)


def test_leave_one_out_formula_equals_refitting(data):
    x, y = data[0][:40], data[1][:40]
    others = [np.arange(40) != i for i in range(40)]
    refitted = [y[i] - Ridge(3.0).fit(x[o], y[o]).predict(x[i]) for i, o in enumerate(others)]
    np.testing.assert_allclose(Ridge(3.0).fit(x, y).leave_one_out_errors(), refitted, rtol=1e-8)


def test_repeated_column_gives_the_smallest_weights():
    x = np.random.default_rng(0).normal(size=(30, 1))
    model = Ridge().fit(np.hstack([x, x]), 4 * x[:, 0])
    np.testing.assert_allclose(model.weights, [2, 2], atol=1e-10)


def test_r_squared_is_zero_for_the_average_and_one_for_the_truth(data):
    y = data[1]
    assert r_squared(y, np.full(len(y), y.mean())) == pytest.approx(0)
    assert r_squared(y, y) == 1
