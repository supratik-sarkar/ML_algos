"""Reference: scikit-learn 1.x and SciPy."""

from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import minimize, rosen, rosen_der
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression as Reference
from sklearn.preprocessing import StandardScaler

from classical_ml.logistic import LogisticRegression, sigmoid
from classical_ml.optimisers import lbfgs


@pytest.fixture(scope="module")
def data():
    x, y = load_breast_cancer(return_X_y=True)
    return StandardScaler().fit_transform(x), y


@pytest.mark.parametrize("optimiser", ["newton", "lbfgs", "momentum"])
def test_same_weights_as_scikit_learn(data, optimiser):
    x, y = data
    ours = LogisticRegression(1.0, optimiser).fit(x, y)
    theirs = Reference(tol=1e-12, solver="newton-cholesky", max_iter=200).fit(x, y)
    assert ours.result.converged
    np.testing.assert_allclose(ours.weights, theirs.coef_[0], atol=1e-6)
    np.testing.assert_allclose(ours.predict_proba(x), theirs.predict_proba(x)[:, 1], atol=1e-6)


def test_every_newton_step_goes_down(data):
    values = LogisticRegression(1.0, "newton").fit(*data).result.values
    assert all(b <= a for a, b in pairwise(values))


def test_lbfgs_finds_the_same_point_as_scipy_on_a_curved_valley():
    start = np.array([-1.2, 1.0, 0.8, 1.1])
    ours = lbfgs(lambda v: (float(rosen(v)), rosen_der(v)), start, tol=1e-8)
    theirs = minimize(rosen, start, jac=rosen_der, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-10})
    np.testing.assert_allclose(ours.x, theirs.x, atol=1e-5)


def test_sigmoid_survives_large_numbers():
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(sigmoid(np.array([-1e4, 0, 1e4])), [0, 0.5, 1])


def test_unknown_optimiser_is_refused(data):
    with pytest.raises(ValueError, match="unknown optimiser"):
        LogisticRegression(optimiser="guess").fit(*data)
