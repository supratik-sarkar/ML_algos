"""Reference: scikit-learn 1.x from the same starting labels."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.mixture import GaussianMixture as Reference
from sklearn.preprocessing import StandardScaler

from classical_ml.mixture import GaussianMixture, kmeans


@pytest.fixture(scope="module")
def data():
    x = StandardScaler().fit_transform(load_wine().data)
    return x[:, [0, 6, 9, 12]]


def test_same_mixture_as_scikit_learn(data):
    labels = kmeans(data, 3, np.random.default_rng(0))[1]
    ours = GaussianMixture(3, tol=1e-12, steps=5000).fit(data, np.random.default_rng(0), labels)
    first = GaussianMixture(3, steps=0).fit(data, np.random.default_rng(0), labels)
    theirs = Reference(
        3,
        tol=1e-12,
        max_iter=5000,
        weights_init=first.weights,
        means_init=first.means,
        precisions_init=np.linalg.inv(first.covariances),
    ).fit(data)
    assert ours.log_likelihood(data) == pytest.approx(theirs.score(data), abs=1e-7)
    np.testing.assert_allclose(ours.means, theirs.means_, atol=1e-4)
    assert ours.bic(data) == pytest.approx(theirs.bic(data), rel=1e-7)


def test_likelihood_never_falls(data):
    history = GaussianMixture(4, floor=0).fit(data, np.random.default_rng(3)).history
    assert (np.diff(history) > -1e-10).all()


def test_kmeans_is_as_tight_as_scikit_learn(data):
    centres, labels = min(
        (kmeans(data, 3, np.random.default_rng(s)) for s in range(10)),
        key=lambda r: ((data - r[0][r[1]]) ** 2).sum(),
    )
    ours = ((data - centres[labels]) ** 2).sum()
    assert ours <= KMeans(3, n_init=10, random_state=0).fit(data).inertia_ * (1 + 1e-6)
