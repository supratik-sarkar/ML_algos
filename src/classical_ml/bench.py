"""Run each method on a public data set, next to a standard library and a simple rule.

The data sets ship with scikit-learn and statsmodels, so nothing is downloaded.
"""

from __future__ import annotations

import platform
import statistics
import time
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from numpy.typing import NDArray
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression as SkLogistic
from sklearn.linear_model import RidgeCV
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture as SkMixture
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .boosting import GradientBoosting
from .gaussian_process import GaussianProcess, Seasonal, Smooth
from .kalman import LocalLevel
from .linear import Ridge
from .logistic import LogisticRegression, sigmoid
from .mixture import GaussianMixture, kmeans
from .uncertainty import brier, calibration_error, conformal_width, coverage, isotonic, platt, track

Array = NDArray[np.float64]
Outcome = dict[str, Any]


def _ms(run: Callable[[], object], repeats: int = 7) -> float:
    """Median milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(1000 * (time.perf_counter() - start))
    return round(statistics.median(times), 2)


def _standardise(x: Array) -> Array:
    return (x - x.mean(0)) / x.std(0)


def linear() -> Outcome:
    x, y = datasets.load_diabetes(return_X_y=True, scaled=False)
    x = _standardise(x)
    penalties = np.logspace(-2, 4, 61)
    fits = [Ridge(p).fit(x, y) for p in penalties]
    errors = [float(np.sqrt((m.leave_one_out_errors() ** 2).mean())) for m in fits]
    best = int(np.argmin(errors))

    def refit() -> list[float]:
        rows = np.arange(len(y))
        return [
            float(y[i] - Ridge(penalties[best]).fit(x[rows != i], y[rows != i]).predict(x[i])) for i in rows
        ]

    return {
        "data": "diabetes, 442 patients, 10 measurements (scikit-learn)",
        "best_penalty": float(penalties[best]),
        "penalty_chosen_by_scikit_learn": float(RidgeCV(alphas=penalties).fit(x, y).alpha_),
        "error": {
            "ridge, best penalty": errors[best],
            "no penalty": float(np.sqrt((Ridge().fit(x, y).leave_one_out_errors() ** 2).mean())),
            "always the average": float(y.std() * len(y) / (len(y) - 1)),
        },
        "ms_formula": _ms(lambda: Ridge(penalties[best]).fit(x, y).leave_one_out_errors()),
        "ms_refitting": _ms(refit, 3),
        "curve": {
            "penalty": penalties.tolist(),
            "error": errors,
            "weights": [m.weights.tolist() for m in fits],
        },
    }


def logistic() -> Outcome:
    x, y = datasets.load_breast_cancer(return_X_y=True)
    x = _standardise(x)
    exact = LogisticRegression(optimiser="newton").fit(x, y, tol=1e-10).result.value
    out: Outcome = {"data": "breast cancer, 569 samples, 30 measurements (scikit-learn)", "optimisers": {}}
    for name, label in (
        ("gradient", "gradient steps"),
        ("momentum", "with momentum"),
        ("lbfgs", "L-BFGS"),
        ("newton", "Newton"),
    ):
        values = (
            LogisticRegression(optimiser=name)
            .fit(x, y, max_steps=3000 if name == "gradient" else None)
            .result.values
        )
        gaps = [max((v - exact) / exact, 0.0) for v in values]
        steps = next((i for i, g in enumerate(gaps) if g < 1e-6), None)
        out["optimisers"][label] = {
            "steps_to_one_millionth": steps,
            "ms": _ms(partial(LogisticRegression(optimiser=name).fit, x, y, max_steps=steps or 3000), 5),
            "gaps": gaps[:301],
        }
    out["ms_scikit_learn"] = _ms(lambda: SkLogistic(tol=1e-6, max_iter=1000).fit(x, y))
    return out


def boosting(splits: int = 5, repeats: int = 3) -> Outcome:
    x, digit = datasets.load_digits(return_X_y=True)
    y = digit % 2
    scores: dict[str, list[float]] = {}
    curves = []
    for seed in range(splits):
        a, b, ya, yb = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=digit)
        ours = GradientBoosting("logistic", trees=150, depth=3).fit(a, ya)
        staged = ((ours.staged_scores(b) > 0) == yb).mean(1)
        curves.append(staged.tolist())
        mean, sd = a.mean(0), a.std(0) + 1e-9
        for name, accuracy in (
            ("boosted trees", staged[-1]),
            (
                "boosted trees, scikit-learn",
                GradientBoostingClassifier(n_estimators=150, random_state=0).fit(a, ya).score(b, yb),
            ),
            (
                "logistic regression",
                (
                    (LogisticRegression(1.0).fit((a - mean) / sd, ya).predict_proba((b - mean) / sd) > 0.5)
                    == yb
                ).mean(),
            ),
        ):
            scores.setdefault(name, []).append(float(accuracy))
    return {
        "data": "digits, 1,797 images of 8 by 8 pixels: is the digit odd? (scikit-learn)",
        "splits": splits,
        "accuracy": {
            k: {"mean": float(np.mean(v)), "lowest": min(v), "highest": max(v)} for k, v in scores.items()
        },
        "ms_fit": _ms(lambda: GradientBoosting("logistic", trees=150, depth=3).fit(a, ya), repeats),
        "ms_fit_scikit_learn": _ms(
            lambda: GradientBoostingClassifier(n_estimators=150, random_state=0).fit(a, ya), repeats
        ),
        "curve": np.mean(curves, axis=0).tolist(),
    }


def _carbon_dioxide() -> tuple[Array, Array]:
    series = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    return series.index.year.to_numpy() + (series.index.month.to_numpy() - 0.5) / 12, series.to_numpy(float)


def _gaussian_process(t: Array, y: Array) -> GaussianProcess:
    kernels: list[Smooth | Seasonal] = [Smooth(), Smooth(), Seasonal(1.0)]
    return GaussianProcess(kernels, [(50, 50), (1, 2), (2.5, 1.3, 100)], 0.3).fit(t, y)


def gaussian_process() -> Outcome:
    t, y = _carbon_dioxide()
    known = t < 1992
    model = _gaussian_process(t[known], y[known])
    mean, sd = model.predict(t)
    late = ~known
    truth, count = y[late], int(late.sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        smoothing = (
            ExponentialSmoothing(y[known], trend="add", seasonal="add", seasonal_periods=12)
            .fit()
            .forecast(count)
        )
    last_year = np.resize(y[known][-12:], count)
    inside = np.abs(truth - mean[late]) < 1.96 * sd[late]
    return {
        "data": "monthly carbon dioxide at Mauna Loa, learned until 1991, judged on 1992 to 2001 (statsmodels)",
        "average_error_ppm": {
            "Gaussian process": float(np.abs(truth - mean[late]).mean()),
            "exponential smoothing, statsmodels": float(np.abs(truth - smoothing).mean()),
            "repeat the last year": float(np.abs(truth - last_year).mean()),
        },
        "inside_95_band": float(inside.mean()),
        "settings": dict(
            zip(
                [
                    "trend_height",
                    "trend_years",
                    "wiggle_height",
                    "wiggle_years",
                    "season_height",
                    "season_roughness",
                    "season_memory_years",
                    "noise",
                ],
                np.exp(model.log_settings).tolist(),
                strict=True,
            )
        ),
        "curve": {"year": t.tolist(), "measured": y.tolist(), "mean": mean.tolist(), "sd": sd.tolist()},
    }


def mixture() -> Outcome:
    x, kind = datasets.load_wine(return_X_y=True)
    x = _standardise(x)[:, [0, 6, 9, 12]]
    bic = {
        k: min(GaussianMixture(k).fit(x, np.random.default_rng(s)).bic(x) for s in range(10))
        for k in range(1, 7)
    }
    fits = [GaussianMixture(3).fit(x, np.random.default_rng(s)) for s in range(10)]
    best = max(fits, key=lambda m: m.log_likelihood(x))
    groups = [kmeans(x, 3, np.random.default_rng(s)) for s in range(10)]
    tight = min(groups, key=lambda g: ((x - g[0][g[1]]) ** 2).sum())
    return {
        "data": "wine, 178 bottles from 3 growers, 4 of 13 measurements (scikit-learn). The grower is never shown",
        "bic": bic,
        "chosen_groups": min(bic, key=lambda k: bic[k]),
        "agreement_with_growers": {
            "Gaussian mixture": float(adjusted_rand_score(kind, best.predict(x))),
            "Gaussian mixture, scikit-learn": float(
                adjusted_rand_score(kind, SkMixture(3, n_init=10, random_state=0).fit(x).predict(x))
            ),
            "k-means": float(adjusted_rand_score(kind, tight[1])),
            "k-means, scikit-learn": float(
                adjusted_rand_score(kind, KMeans(3, n_init=10, random_state=0).fit(x).labels_)
            ),
        },
        "points": x[:, [2, 1]].tolist(),
        "group": best.predict(x).tolist(),
        "grower": kind.tolist(),
        "means": best.means[:, [2, 1]].tolist(),
        "covariances": best.covariances[:, [2, 1]][:, :, [2, 1]].tolist(),
    }


def kalman() -> Outcome:
    y = sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)
    model = LocalLevel().fit(y)
    f = model.filter(y)
    level, var = model.smooth(y)
    late = np.arange(20, len(y))
    spread = np.sqrt(f.predicted_var + model.noise)
    running = np.array([y[:t].mean() for t in late])

    def rmse(guess: Array) -> float:
        return float(np.sqrt(((y[late] - guess) ** 2).mean()))

    return {
        "data": "yearly flow of the Nile at Aswan, 1871 to 1970 (statsmodels). Next-year guesses from 1891 on",
        "noise_variance": model.noise,
        "drift_variance": model.drift,
        "next_year_error": {
            "local level": rmse(f.predicted[late]),
            "same as this year": rmse(y[late - 1]),
            "average so far": rmse(running),
        },
        "inside_95_band": float((np.abs(y - f.predicted)[late] < 1.96 * spread[late]).mean()),
        "curve": {
            "year": list(range(1871, 1971)),
            "flow": y.tolist(),
            "level": level.tolist(),
            "sd": np.sqrt(var).tolist(),
        },
    }


def _bands() -> dict[str, dict[str, float]]:
    """The share of new values inside a 95% band: the band of the method, and one from errors on set-aside data."""
    x, y = datasets.load_diabetes(return_X_y=True, scaled=False)
    before, after = [], []
    for seed in range(50):
        a, b, ya, yb = train_test_split(_standardise(x), y, test_size=0.2, random_state=seed)
        a, c, ya, yc = train_test_split(a, ya, test_size=0.25, random_state=seed)
        model = Ridge(10.0).fit(a, ya)
        usual = 1.96 * float((ya - model.predict(a)).std(ddof=a.shape[1] + 1))
        before.append(coverage(yb, model.predict(b), usual))
        after.append(coverage(yb, model.predict(b), conformal_width(yc - model.predict(c), 0.95)))
    found = {"ridge regression": {"own": float(np.mean(before)), "corrected": float(np.mean(after))}}

    t, co2 = _carbon_dioxide()

    def forecast(known: float, until: float) -> tuple[Array, Array, Array]:
        past, late = t < known, (t >= known) & (t < until)
        mean, sd = _gaussian_process(t[past], co2[past]).predict(t[late])
        return co2[late], mean, sd

    truth, mean, sd = forecast(1982, 1992)  # the same task ten years earlier shows how far to trust the band
    stretch = conformal_width((truth - mean) / sd, 0.95)
    truth, mean, sd = forecast(1992, 2002)
    z = (truth - mean) / sd
    found["Gaussian process"] = {
        "own": coverage(truth, mean, 1.96 * sd),
        "corrected": coverage(truth, mean, stretch * sd),
        "stretch": stretch / 1.96,
        "corrected every month": coverage(z, np.zeros(len(z)), track(z, 0.95, 1.96)),
        "average_stretch_every_month": float(track(z, 0.95, 1.96).mean() / 1.96),
    }

    nile = sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)
    level = LocalLevel().fit(nile[:50])
    f = level.filter(nile)
    z = (nile - f.predicted) / np.sqrt(f.predicted_var + level.noise)
    found["Kalman filter"] = {
        "own": coverage(z[50:], np.zeros(50), 1.96),
        "corrected": coverage(z[50:], np.zeros(50), conformal_width(z[10:50], 0.95)),
    }
    return found


def _probabilities(splits: int = 10) -> dict[str, dict[str, dict[str, float]]]:
    """How far probabilities are from what happens, before and after a correction on set-aside data."""
    cancer = datasets.load_breast_cancer(return_X_y=True)
    images, digit = datasets.load_digits(return_X_y=True)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, x, y in (
        ("logistic regression", _standardise(cancer[0]), cancer[1]),
        ("boosted trees", images, digit % 2),
    ):
        rows: dict[str, list[tuple[float, float]]] = {}
        for seed in range(splits):
            a, b, ya, yb = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=y)
            a, c, ya, yc = train_test_split(a, ya, test_size=0.3, random_state=seed, stratify=ya)
            if name == "logistic regression":
                model = LogisticRegression(1.0).fit(a, ya)
                sc, sb = (z @ model.weights + model.intercept for z in (c, b))
            else:
                trees = GradientBoosting("logistic", trees=150, depth=3).fit(a, ya)
                sc, sb = trees.staged_scores(c)[-1], trees.staged_scores(b)[-1]
            for how, p in (
                ("own", sigmoid(sb)),
                ("two numbers (Platt)", platt(sc, yc)(sb)),
                ("steps (isotonic)", isotonic(sc, yc)(sb)),
            ):
                rows.setdefault(how, []).append((calibration_error(p, yb), brier(p, yb)))
        out[name] = {
            k: {"calibration_error": float(np.mean(v, 0)[0]), "brier": float(np.mean(v, 0)[1])}
            for k, v in rows.items()
        }
    return out


def uncertainty() -> Outcome:
    x, grower = datasets.load_wine(return_X_y=True)
    x = _standardise(x)[:, [0, 6, 9, 12]]
    fits = [GaussianMixture(3).fit(x, np.random.default_rng(s)) for s in range(10)]
    best = max(fits, key=lambda m: m.log_likelihood(x))
    share = best.predict_proba(x)
    group = share.argmax(1)
    usual = np.array([np.bincount(grower[group == g]).argmax() for g in range(3)])
    return {
        "claimed": 0.95,
        "inside_band": _bands(),
        "probabilities": _probabilities(),
        "mixture": {"says": float(share.max(1).mean()), "is_right": float((usual[group] == grower).mean())},
    }


METHODS: dict[str, Callable[[], Outcome]] = {
    "linear": linear,
    "logistic": logistic,
    "boosting": boosting,
    "gaussian_process": gaussian_process,
    "mixture": mixture,
    "kalman": kalman,
    "uncertainty": uncertainty,
}


def environment() -> dict[str, str]:
    return {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }
