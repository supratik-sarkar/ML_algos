"""Reference: scikit-learn 1.x, the same exact splits. The inputs have no ties, so both must agree."""

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from classical_ml.boosting import GradientBoosting, best_split


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 5))
    return x, np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.1 * rng.normal(size=300)


def test_same_regression_as_scikit_learn(data):
    x, y = data
    ours = GradientBoosting(trees=60, depth=3).fit(x, y)
    theirs = GradientBoostingRegressor(n_estimators=60, max_depth=3, random_state=0).fit(x, y)
    np.testing.assert_allclose(ours.predict(x), theirs.predict(x), atol=1e-8)


def test_same_probabilities_as_scikit_learn(data):
    x, y = data[0], (data[1] > 0).astype(int)
    ours = GradientBoosting("logistic", trees=40, depth=2).fit(x, y)
    theirs = GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=0).fit(x, y)
    np.testing.assert_allclose(ours.predict(x), theirs.predict_proba(x)[:, 1], atol=1e-8)


def test_training_error_never_rises(data):
    x, y = data
    errors = ((GradientBoosting(trees=50).fit(x, y).staged_scores(x) - y) ** 2).mean(1)
    assert (np.diff(errors) <= 1e-12).all()


def test_no_cut_between_equal_values():
    x = np.array([[1.0], [1.0], [1.0], [2.0]])
    gain, _, threshold = best_split(x, np.array([0.0, 5.0, 0.0, 9.0]))
    assert gain > 0 and threshold == 1.5
    assert best_split(np.ones((4, 1)), np.arange(4.0))[0] == 0
