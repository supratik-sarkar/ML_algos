"""k-means and Gaussian mixtures by expectation-maximisation. Mathematics: docs/mixture.md"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp

Array = NDArray[np.float64]


def kmeans(x: Array, k: int, rng: np.random.Generator, steps: int = 300) -> tuple[Array, NDArray[np.intp]]:
    """Centres and labels. Starts far apart (k-means++), then alternates assignment and average."""
    centres = [x[rng.integers(len(x))]]
    while len(centres) < k:
        d2 = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    c = np.array(centres)
    for _ in range(steps):
        labels = ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)
        new = np.array([x[labels == j].mean(0) if (labels == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c, rtol=0, atol=1e-12):
            break
        c = new
    return c, labels


class GaussianMixture:
    """k bell-shaped clouds, each with its own centre, shape and weight."""

    def __init__(self, k: int, floor: float = 1e-6, tol: float = 1e-8, steps: int = 1000) -> None:
        self.k, self.floor, self.tol, self.steps = k, floor, tol, steps

    def _maximise(self, x: Array, share: Array) -> None:
        size = share.sum(0) + 10 * np.finfo(float).eps
        self.weights = size / size.sum()
        self.means = share.T @ x / size[:, None]
        self.covariances = np.array(
            [
                (share[:, j] * (x - m).T) @ (x - m) / size[j] + self.floor * np.eye(x.shape[1])
                for j, m in enumerate(self.means)
            ]
        )

    def _log_joint(self, x: Array) -> Array:
        out = np.empty((len(x), self.k))
        for j in range(self.k):
            low = cholesky(self.covariances[j], lower=True)
            z = solve_triangular(low, (x - self.means[j]).T, lower=True)
            out[:, j] = (
                np.log(self.weights[j])
                - np.log(np.diag(low)).sum()
                - 0.5 * ((z**2).sum(0) + x.shape[1] * np.log(2 * np.pi))
            )
        return out

    def fit(
        self, x: Array, rng: np.random.Generator, labels: NDArray[np.intp] | None = None
    ) -> GaussianMixture:
        if labels is None:
            labels = kmeans(x, self.k, rng)[1]
        self._maximise(x, np.eye(self.k)[labels])
        self.history: list[float] = []
        for _ in range(self.steps):
            joint = self._log_joint(x)
            total = logsumexp(joint, axis=1)
            self.history.append(float(total.mean()))
            if len(self.history) > 1 and self.history[-1] - self.history[-2] < self.tol:
                break
            self._maximise(x, np.exp(joint - total[:, None]))
        return self

    def log_likelihood(self, x: Array) -> float:
        """Average per row."""
        return float(logsumexp(self._log_joint(x), axis=1).mean())

    def predict(self, x: Array) -> NDArray[np.intp]:
        return self._log_joint(x).argmax(1)

    def predict_proba(self, x: Array) -> Array:
        """How much each group is believed to have made each row."""
        joint = self._log_joint(x)
        return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))

    def bic(self, x: Array) -> float:
        """Fit plus a price for every free number. Lower is better."""
        d = x.shape[1]
        free = self.k * d + self.k * d * (d + 1) // 2 + self.k - 1
        return -2 * len(x) * self.log_likelihood(x) + free * float(np.log(len(x)))
