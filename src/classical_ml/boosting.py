"""Gradient-boosted regression trees with exact splits. Mathematics: docs/boosting.md"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .logistic import sigmoid

Array = NDArray[np.float64]


@dataclass
class Node:
    value: float
    feature: int = -1  # -1 marks a leaf
    threshold: float = 0.0
    left: Node | None = None
    right: Node | None = None


def best_split(x: Array, target: Array) -> tuple[float, int, float]:
    """The cut that lowers the squared error most: (gain, feature, threshold). A gain of 0 means none."""
    n = len(target)
    order = np.argsort(x, axis=0, kind="stable")
    values = np.take_along_axis(x, order, axis=0)
    left = np.cumsum(target[order], axis=0)[:-1]
    count = np.arange(1, n)[:, None]
    total = target.sum()
    gain = left**2 / count + (total - left) ** 2 / (n - count) - total**2 / n
    gain[values[1:] <= values[:-1]] = 0  # no cut between equal values
    row, feature = np.unravel_index(int(np.argmax(gain)), gain.shape)
    return (
        float(gain[row, feature]),
        int(feature),
        float((values[row, feature] + values[row + 1, feature]) / 2),
    )


def grow(x: Array, target: Array, curvature: Array, depth: int) -> Node:
    """A tree that predicts one Newton step per leaf: sum of targets over sum of curvatures."""
    node = Node(float(target.sum() / max(curvature.sum(), 1e-150)))
    if depth == 0 or len(target) < 2:
        return node
    gain, feature, threshold = best_split(x, target)
    if gain <= 1e-12:
        return node
    goes_left = x[:, feature] <= threshold
    node.feature, node.threshold = feature, threshold
    node.left = grow(x[goes_left], target[goes_left], curvature[goes_left], depth - 1)
    node.right = grow(x[~goes_left], target[~goes_left], curvature[~goes_left], depth - 1)
    return node


def predict_tree(node: Node, x: Array) -> Array:
    out = np.full(len(x), node.value)
    if node.left is not None and node.right is not None:
        goes_left = x[:, node.feature] <= node.threshold
        out[goes_left] = predict_tree(node.left, x[goes_left])
        out[~goes_left] = predict_tree(node.right, x[~goes_left])
    return out


class GradientBoosting:
    """``loss="squared"`` predicts a number, ``loss="logistic"`` the log-odds of label 1."""

    def __init__(self, loss: str = "squared", trees: int = 100, depth: int = 3, rate: float = 0.1) -> None:
        if loss not in ("squared", "logistic"):
            raise ValueError(f"unknown loss: {loss}")
        self.loss, self.n_trees, self.depth, self.rate = loss, trees, depth, rate

    def fit(self, x: Array, y: NDArray[np.number]) -> GradientBoosting:
        target = y.astype(float)
        mean = float(target.mean())
        self.start = mean if self.loss == "squared" else float(np.log(mean / (1 - mean)))
        score, self.trees = np.full(len(x), self.start), []
        for _ in range(self.n_trees):
            p = score if self.loss == "squared" else sigmoid(score)
            curvature = np.ones(len(x)) if self.loss == "squared" else p * (1 - p)
            tree = grow(x, target - p, curvature, self.depth)
            score += self.rate * predict_tree(tree, x)
            self.trees.append(tree)
        return self

    def staged_scores(self, x: Array) -> Array:
        """The prediction after each tree, one row per tree."""
        steps = np.array([self.rate * predict_tree(t, x) for t in self.trees])
        return self.start + np.cumsum(steps, axis=0)

    def predict(self, x: Array) -> Array:
        """A number, or the probability of label 1."""
        score = self.staged_scores(x)[-1]
        return score if self.loss == "squared" else sigmoid(score)
