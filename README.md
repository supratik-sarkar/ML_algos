# Classical ML

Six classical machine-learning methods in NumPy, short enough to read. Each is checked against a standard library, tried on public data, and asked one more question: **does it know how sure it may be?**

[![CI](https://github.com/supratik-sarkar/ML_algos/actions/workflows/ci.yml/badge.svg)](https://github.com/supratik-sarkar/ML_algos/actions/workflows/ci.yml)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-phone-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-phone-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-dark.svg">
  <img src="docs/images/panel-light.svg" alt="Animated result. Ten years of carbon dioxide forecasts, one dot for each month. The 95% band of the model holds 37% of the measurements. The band that is corrected after every month holds 94%." width="860">
</picture>

This forecast misses by 1.6 ppm on average over ten years, which is good. But its 95% band held only 37% of the measurements. The usual repair made that worse, 23%. One that corrects itself after every month held 94%. [How, and what it costs](docs/uncertainty.md)

## Why this exists

A library call hides the method, and a textbook hides what goes wrong in code. Neither tells you when to distrust the answer. Here each method is one file of NumPy, one page of mathematics in the same symbols, and one test that compares the numbers with scikit-learn, SciPy or statsmodels.

## Methods and results

| Method | Agrees with | On public data | Can you believe how sure it is? |
|---|---|---|---|
| [Ridge regression](docs/linear.md) | scikit-learn, 8 digits | Diabetes: error 54.8, against 77.2 for the average. The best penalty improves this by 0.02 | Yes. Its 95% band holds 95% |
| [Logistic regression, four optimisers](docs/logistic.md) | scikit-learn, 0.000001 | Breast cancer: Newton needs 8 steps, L-BFGS 25, momentum 394 | Yes. Its probabilities are off by 0.03 on average |
| [Gradient-boosted trees](docs/boosting.md) | scikit-learn, 8 decimals | Odd digits: 98.1% right, logistic regression 91.6% | Yes. Off by 0.02 |
| [Gaussian process](docs/gaussian_process.md) | scikit-learn, 8 decimals | Carbon dioxide: 1.6 ppm off, as good as exponential smoothing | **No.** 95% band holds 37% |
| [k-means and Gaussian mixture](docs/mixture.md) | scikit-learn, likelihood to 7 decimals | Wine: finds the 3 growers with agreement 0.91, k-means 0.85 | Yes. 98% sure, 97% right |
| [Kalman filter](docs/kalman.md) | statsmodels, 6 digits | The Nile: next year's error 140, "same as this year" 157 | Yes. 95% band holds all of 50 years |

The last column is measured on data that the method has not seen, except for the mixture, which never sees the growers. Every number is in [`docs/results/benchmark.json`](docs/results/benchmark.json). There is also a comparison of [20 ways to find anomalies](anomaly/README.md).

## Quick start

You need Python 3.12 or newer. The first run installs into `.venv`; after that it works offline, because the data come with the libraries.

```bash
git clone https://github.com/supratik-sarkar/ML_algos.git
cd ML_algos
make demo
```

```text
Ridge regression, diabetes          error, leave one out
  best penalty 54.77   no penalty 54.79   always the average 77.18
Logistic regression, breast cancer  steps to within a millionth of the best
  gradient steps over 3000   with momentum 394   L-BFGS 25   Newton 8
...
```

Or use one method in Python:

```python
import numpy as np
from classical_ml.kalman import LocalLevel

flow = np.array([1120, 1160, 963, 1210, 1160, np.nan, 813, 1230], dtype=float)
level, variance = LocalLevel().fit(flow).smooth(flow)
```

## How it is built

```mermaid
flowchart LR
    O[optimisers<br/>gradient, L-BFGS, Newton] --> L[logistic regression]
    O --> G[Gaussian process]
    O --> K[Kalman filter]
    L --> B[boosted trees]
    R[ridge regression]
    M[k-means, mixture]
    L & G & K & B & R & M --> T{{tests against<br/>scikit-learn, SciPy, statsmodels}}
    L & G & K & B & R & M --> P[benchmarks on<br/>public data]
```

| Command | What it does | You get |
|---|---|---|
| `make demo` | Runs all six methods | A summary in the terminal |
| `make test` | Compares every method with a standard library | Pass or fail |
| `make bench` | Repeats the measurements | `docs/results/benchmark.json` and the figures |
| `make anomaly` | Compares the anomaly detectors | A table in the terminal |
| `make lint` | Style and type checks | Pass or fail |

## Compared with the libraries

The answers are the same; the speed is not. Boosted trees take about 2.6 times as long to fit as scikit-learn's. The other methods are tested on small data only. Use the libraries for real work, and this to see what they do.

## What is from when

The six methods, the tests and the documents are from December 2026. The [anomaly detectors](anomaly/README.md) are from 2025, the [linear regression notebook](2022/README.md) from 2022.

## Limits

- Small data. The Gaussian process grows with the cube of the number of rows, and the trees try every cut.
- One input for the Gaussian process, one series for the Kalman filter, two classes for the classifiers.
- No missing values, except in the Kalman filter.

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [MIT](LICENSE).
