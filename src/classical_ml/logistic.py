"""Logistic regression with a choice of optimiser. Mathematics: docs/logistic.md"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import optimisers
from .optimisers import Array, Result


def sigmoid(z: Array) -> Array:
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


class LogisticRegression:
    """Labels are 0 or 1. The penalty applies to the weights and not to the intercept."""

    def __init__(self, penalty: float = 1.0, optimiser: str = "newton") -> None:
        self.penalty, self.optimiser = penalty, optimiser

    def fit(
        self, x: Array, y: NDArray[np.integer], tol: float = 1e-8, max_steps: int | None = None
    ) -> LogisticRegression:
        a = np.column_stack([x, np.ones(len(x))])
        target = y.astype(float)
        weight = np.full(a.shape[1], self.penalty)
        weight[-1] = 0.0

        def f(w: Array) -> tuple[float, Array]:
            z = a @ w
            loss = np.logaddexp(0, z).sum() - target @ z + 0.5 * weight @ w**2
            return float(loss), a.T @ (sigmoid(z) - target) + weight * w

        def hessian(w: Array) -> Array:
            p = sigmoid(a @ w)
            return (a.T * (p * (1 - p))) @ a + np.diag(weight)

        start = np.zeros(a.shape[1])
        if self.optimiser == "newton":
            self.result: Result = optimisers.newton(f, hessian, start, tol=tol, max_steps=max_steps or 50)
        elif self.optimiser == "lbfgs":
            self.result = optimisers.lbfgs(f, start, tol=tol, max_steps=max_steps or 500)
        elif self.optimiser in ("gradient", "momentum"):
            # The curvature never exceeds this, so the step is always safe.
            rate = 1 / (np.linalg.norm(a, 2) ** 2 / 4 + self.penalty)
            self.result = optimisers.gradient_descent(
                f,
                start,
                float(rate),
                momentum=self.optimiser == "momentum",
                tol=tol,
                max_steps=max_steps or 10_000,
            )
        else:
            raise ValueError(f"unknown optimiser: {self.optimiser}")
        self.weights, self.intercept = self.result.x[:-1], float(self.result.x[-1])
        return self

    def predict_proba(self, x: Array) -> Array:
        """The probability of label 1."""
        return sigmoid(x @ self.weights + self.intercept)
