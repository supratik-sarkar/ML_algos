"""Reference: statsmodels, and the estimates for the Nile printed in Durbin and Koopman (2012), section 2.10."""

import numpy as np
import pytest
import statsmodels.api as sm

from classical_ml.kalman import LocalLevel


@pytest.fixture(scope="module")
def nile():
    return sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)


def reference(y, noise, drift):
    model = sm.tsa.UnobservedComponents(
        y, "local level", initialization="approximate_diffuse", loglikelihood_burn=1, initial_variance=1e12
    )
    return model.smooth([noise, drift])


def test_same_levels_as_statsmodels(nile):
    ours, theirs = LocalLevel(15099, 1469.1), reference(nile, 15099, 1469.1)
    f = ours.filter(nile)
    np.testing.assert_allclose(f.level, theirs.filtered_state[0], rtol=1e-6)
    np.testing.assert_allclose(f.level_var, theirs.filtered_state_cov[0, 0], rtol=1e-6)
    level, var = ours.smooth(nile)
    np.testing.assert_allclose(level, theirs.smoothed_state[0], rtol=1e-6)
    np.testing.assert_allclose(var, theirs.smoothed_state_cov[0, 0], rtol=1e-6)
    assert f.log_likelihood == pytest.approx(theirs.llf, abs=1e-6)


def test_learned_variances_match_the_published_ones(nile):
    model = LocalLevel().fit(nile)
    assert model.noise == pytest.approx(15099, rel=1e-3)
    assert model.drift == pytest.approx(1469.1, rel=2e-3)


def test_missing_years_widen_the_band_and_match_statsmodels(nile):
    y = nile.copy()
    y[20:40] = np.nan
    ours, theirs = LocalLevel(15099, 1469.1), reference(y, 15099, 1469.1)
    level, var = ours.smooth(y)
    np.testing.assert_allclose(level, theirs.smoothed_state[0], rtol=1e-6)
    assert var[30] > 3 * ours.smooth(nile)[1][30]


def test_a_gap_at_the_start_is_allowed(nile):
    y = nile.copy()
    y[:3] = np.nan
    level, var = LocalLevel(15099, 1469.1).smooth(y)
    assert np.isfinite(level).all() and var[0] > var[3]


def test_forecast_grows_less_certain(nile):
    mean, var = LocalLevel(15099, 1469.1).forecast(nile, 5)
    assert np.ptp(mean) == 0 and (np.diff(var) == pytest.approx(1469.1))
