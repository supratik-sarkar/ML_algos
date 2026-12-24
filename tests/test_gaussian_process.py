"""Reference: scikit-learn 1.x with the same kernels."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, ExpSineSquared, WhiteKernel

from classical_ml.gaussian_process import GaussianProcess, Seasonal, Smooth


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(0, 6, 60))
    return x, 0.3 * x + np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 60)


def model():
    return GaussianProcess([Smooth(), Seasonal(1.0)], [(1.5, 4.0), (1.0, 1.3, 20.0)], 0.3)


def reference():
    return (
        ConstantKernel(1.5**2) * RBF(4.0)
        + ConstantKernel(1.0) * ExpSineSquared(1.3, 1.0, periodicity_bounds="fixed") * RBF(20.0)
        + WhiteKernel(0.3**2)
    )


def test_same_predictions_as_scikit_learn(data):
    x, y = data
    new = np.linspace(-1, 8, 40)
    mean, sd = model().fit(x, y, learn=False).predict(new)
    theirs = GaussianProcessRegressor(reference(), optimizer=None, alpha=0).fit(x[:, None], y - y.mean())
    their_mean, their_sd = theirs.predict(new[:, None], return_std=True)
    np.testing.assert_allclose(mean - y.mean(), their_mean, atol=1e-8)
    np.testing.assert_allclose(sd, their_sd, atol=1e-8)


def test_likelihood_slope_matches_small_steps(data):
    x, y = data
    m = model()
    _, slope = m.log_likelihood(x, y - y.mean(), m.log_settings)
    steps = approx_fprime(m.log_settings, lambda s: m.log_likelihood(x, y - y.mean(), s)[0], 1e-6)
    np.testing.assert_allclose(slope, steps, rtol=1e-3, atol=1e-3)


def test_learned_settings_explain_the_data_as_well_as_scikit_learn(data):
    x, y = data
    m = model().fit(x, y)
    ours = m.log_likelihood(x, y - y.mean(), m.log_settings)[0]
    theirs = GaussianProcessRegressor(reference(), alpha=0).fit(x[:, None], y - y.mean())
    assert ours > theirs.log_marginal_likelihood_value_ - 1e-2
