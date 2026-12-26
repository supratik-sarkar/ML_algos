# How sure may a method be?

Code: [`uncertainty.py`](../src/classical_ml/uncertainty.py) · Test: [`test_uncertainty.py`](../tests/test_uncertainty.py)

Every method here says more than a number: a band around a forecast, or a probability. This page checks whether to believe it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/uncertainty-dark.png">
  <img src="images/uncertainty-light.png" alt="Share of new values inside a 95% band. Ridge regression 95%, Kalman filter 100%, Gaussian process 37%. Corrected with an earlier decade, the Gaussian process falls to 23%. Corrected after every month, it reaches 94%." width="620">
</picture>

## Bands

**From set-aside errors.** Take $n$ errors that the method has not learned from, sort their sizes, and use the one at place $\lceil (n+1)(1-\alpha)\rceil$ as the width. If the next error comes from the same source, it is inside with probability at least $1-\alpha$, whatever the shape of the errors. This is called conformal prediction.

**Corrected as you go.** When the source changes, that promise is gone. Instead, start with any width $w$ and correct it after each value:

$$w_{t+1} = w_t + \eta\,(\mathbf 1[\text{miss}] - \alpha).$$

A miss widens the band a lot, a hit narrows it a little. If $w$ does not grow or shrink for ever, the share of misses has to approach $\alpha$. Here $\eta = 1$ standard deviation, chosen before the test.

| Method, on data it has not seen | Its own 95% band holds | From set-aside errors | Corrected as you go |
|---|---:|---:|---:|
| Ridge regression, diabetes, 50 splits | 95% | 95% | |
| Kalman filter, the Nile, last 50 years | 100% | 100% | |
| Gaussian process, carbon dioxide, 1992 to 2001 | **37%** | **23%** | 94% |

**The correction can make it worse.** Forecasting 1982 to 1991 in the same way, the Gaussian process was too careful, so the errors from that decade say "make the band narrower". In the next decade the growth slowed down, and the narrower band holds even less. Correcting after every month works, because it does not assume that the future is like the past. It has a price: the band is on average twice as wide, and it needs the true value of each month before the next one.

## Probabilities

If a method says 80%, it should be right in 80% of such cases. The calibration error is the average distance from that, over ten groups. Two ways to correct it on set-aside data: **Platt** fits a logistic curve with two numbers, **isotonic** fits the best steps that never fall.

| Average of 10 splits | Calibration error, as it is | Platt | Isotonic |
|---|---:|---:|---:|
| Logistic regression, breast cancer | 0.028 | 0.032 | 0.030 |
| Boosted trees, odd digits | 0.017 | 0.016 | 0.016 |

**Nothing to repair.** Both methods are honest already, and a correction learned from about 120 or 380 rows adds as much noise as it removes. Measure first.

The Gaussian mixture is on average 98% sure of a bottle's group, and the group is right for 97% of them.

## Limits

Set-aside errors need the new data to be like the old. The Kalman filter and the Gaussian process are each tested on one series, so their shares are one story, not an average.
