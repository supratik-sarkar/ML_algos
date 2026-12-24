"""Compare the detectors on made-up data where the anomalies are known. Works offline.

Two sets of 20: hourly series with a daily rhythm and 3% added spikes, and tables with 6 columns
and 3% shifted rows. A detector only gives scores. They are judged with average precision: 1.0
means that every anomaly is ranked above every normal point, 0.03 is what guessing gives.
"""

from __future__ import annotations

import argparse
import json
import statistics
import warnings
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from non_time_series_anomaly import non_time_series_anomaly_multivariate, synth_tabular
from time_series_anomaly import synth_timeseries, time_series_anomaly_univariate

HERE = Path(__file__).parent
SERIES = time_series_anomaly_univariate()
TABLE = non_time_series_anomaly_multivariate()

Detector = Callable[..., pd.Series]
SERIES_DETECTORS: dict[str, Detector] = {
    "distance from the mean": lambda y: SERIES.simple_stats(y, "zscore"),
    "distance from the median": lambda y: SERIES.simple_stats(y, "modified_z"),
    "outside the box plot": lambda y: SERIES.simple_stats(y, "iqr"),
    "rolling mean, 48 h": lambda y: SERIES.simple_stats(y, "rolling_z"),
    "rolling median, 48 h": lambda y: SERIES.simple_stats(y, "rolling_mad"),
    "remove the daily rhythm (STL)": lambda y: SERIES.decomposition(y, "stl"),
    "ARIMA residual": lambda y: SERIES.decomposition(y, "arima"),
    "isolation forest": lambda y: SERIES.classical_ml(y, "iforest"),
    "local outlier factor": lambda y: SERIES.classical_ml(y, "lof"),
    "nearest neighbours": lambda y: SERIES.classical_ml(y, "knn"),
    "one-class SVM": lambda y: SERIES.classical_ml(y, "ocsvm"),
}
TABLE_DETECTORS: dict[str, Detector] = {
    "isolation forest": lambda x: TABLE.distance_density(x, "iforest"),
    "local outlier factor": lambda x: TABLE.distance_density(x, "lof"),
    "local outlier factor, 40 near": lambda x: TABLE.distance_density(x, "lof", n_neighbors=40),
    "nearest neighbours": lambda x: TABLE.distance_density(x, "knn"),
    "distance to cluster centre": lambda x: TABLE.distance_density(x, "kmeans"),
    "one-class SVM": lambda x: TABLE.distance_density(x, "ocsvm"),
    "kernel density": lambda x: TABLE.distance_density(x, "kde"),
    "Gaussian mixture": lambda x: TABLE.distance_density(x, "gmm"),
    "PCA": lambda x: TABLE.subspace(x),
}


def judge(scores: pd.Series, labels: pd.Series) -> float:
    """Average precision on the points that have a score."""
    return float(average_precision_score(labels.reindex(scores.index), scores))


def compare(sets: int = 20) -> dict[str, dict[str, dict[str, float]]]:
    """Every detector on every set: median, lowest and highest average precision."""
    found: dict[str, dict[str, list[float]]] = {"series": {}, "table": {}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(sets):
            y, y_labels = synth_timeseries(n=1000, seed=seed)
            for name, run in SERIES_DETECTORS.items():
                found["series"].setdefault(name, []).append(judge(run(y), y_labels))
            x, x_labels = synth_tabular(n=1000, seed=seed)
            for name, run in TABLE_DETECTORS.items():
                found["table"].setdefault(name, []).append(judge(run(x), x_labels))
    return {
        kind: {
            name: {
                "median": round(statistics.median(v), 3),
                "lowest": round(min(v), 3),
                "highest": round(max(v), 3),
            }
            for name, v in sorted(rows.items(), key=lambda r: -statistics.median(r[1]))
        }
        for kind, rows in found.items()
    }


def plot(result: dict[str, dict[str, dict[str, float]]], folder: Path) -> None:
    """Dots for the median, lines from lowest to highest."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["series"]
    for theme, back, ink, soft, grid, dot in (
        ("light", "#ffffff", "#1f2328", "#59636e", "#d8dee4", "#257de0"),
        ("dark", "#0d1117", "#f0f6fc", "#9ba6b1", "#30363d", "#338ced"),
    ):
        plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
        figure, axis = plt.subplots(figsize=(6.2, 4.4), facecolor=back)
        axis.set_facecolor(back)
        for i, value in enumerate(rows.values()):
            axis.plot([value["lowest"], value["highest"]], [i, i], color=dot, lw=2, alpha=0.4)
            axis.plot(value["median"], i, "o", color=dot, ms=9, mec=back, mew=2)
            axis.text(1.04, i, f"{value['median']:.2f}", color=ink, va="center")
        axis.set_yticks(range(len(rows)), rows)
        axis.invert_yaxis()
        axis.set_xlim(0, 1.02)
        axis.set_xlabel("Average precision (1 is perfect, 0.03 is guessing)", color=soft)
        axis.grid(axis="x", color=grid, lw=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=ink)
        axis.tick_params(axis="x", colors=soft)
        axis.spines[:].set_visible(False)
        figure.text(
            0.015, 0.95, "Finding spikes in a series with a daily rhythm", color=ink, size=13
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / f"series-{theme}.png", dpi=200, facecolor=back)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", type=int, default=5, help="how many data sets of each kind")
    parser.add_argument("--save", action="store_true", help="write results.json and the chart")
    args = parser.parse_args()
    if args.sets < 1:
        parser.error("--sets must be at least 1")
    result = compare(args.sets)
    for kind, title in (
        ("series", "Spikes in a daily rhythm"),
        ("table", "Shifted rows in a table"),
    ):
        print(f"\n{title}, average precision over {args.sets} sets")
        for name, value in result[kind].items():
            bar = "#" * round(value["median"] * 20)
            print(f"  {name:30} {value['median']:.2f}  {bar}")
    if args.save:
        (HERE / "results.json").write_text(
            json.dumps({"sets": args.sets, **result}, indent=2) + "\n"
        )
        plot(result, HERE.parent / "docs" / "images")


if __name__ == "__main__":
    main()
