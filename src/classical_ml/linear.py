"""Ridge regression for every penalty at once, with an exact leave-one-out error. Mathematics: docs/linear.md"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class Ridge:
    """Least squares with a penalty on large weights. ``penalty=0`` is ordinary least squares."""

    def __init__(self, penalty: float = 0.0) -> None:
        self.penalty = penalty

    def fit(self, x: Array, y: Array) -> Ridge:
        self._centre, self._mean = x.mean(0), y.mean()
        u, s, vt = np.linalg.svd(x - self._centre, full_matrices=False)
        # A direction without variation carries no information: leave its weight at zero.
        keep = s > s[0] * max(x.shape) * np.finfo(float).eps
        shrink = np.where(keep, s / (np.where(keep, s, 1.0) ** 2 + self.penalty), 0.0)
        self.weights = vt.T @ (shrink * (u.T @ (y - self._mean)))
        self.intercept = float(self._mean - self._centre @ self.weights)
        # Leverage: how much each row pulls the prediction for itself. The 1/n is the intercept.
        self.leverage = 1 / len(y) + (u**2) @ (shrink * s)
        self.residuals = y - self.predict(x)
        return self

    def predict(self, x: Array) -> Array:
        return self.intercept + x @ self.weights

    def leave_one_out_errors(self) -> Array:
        """The error on each row when the model is fitted without that row. Needs no refitting."""
        return self.residuals / (1 - self.leverage)


def r_squared(y: Array, predicted: Array) -> float:
    """The share of the variation in y that the prediction explains."""
    return float(1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum())
