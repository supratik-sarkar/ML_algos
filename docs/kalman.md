# Kalman filter for a wandering level

Code: [`kalman.py`](../src/classical_ml/kalman.py) · Test: [`test_kalman.py`](../tests/test_kalman.py)

**The model.** A level $\mu_t$ moves a little each year, and we measure it with noise:

$$y_t = \mu_t + \varepsilon_t,\ \ \varepsilon_t \sim \mathcal N(0,\sigma^2_\varepsilon), \qquad \mu_{t+1} = \mu_t + \eta_t,\ \ \eta_t \sim \mathcal N(0,\sigma^2_\eta) .$$

**Forward.** Let $a_t, P_t$ be the expected level and its variance before seeing $y_t$. The surprise is $v_t = y_t - a_t$, with variance $F_t = P_t + \sigma^2_\varepsilon$. Move towards the measurement by the share that is not noise:

$$K_t = P_t/F_t, \qquad m_t = a_t + K_t v_t, \qquad V_t = P_t(1-K_t), \qquad a_{t+1} = m_t,\ P_{t+1} = V_t+\sigma^2_\eta .$$

A missing year skips the correction, so the variance simply grows. The first value sets the level, because nothing is known before it.

**Backward.** To estimate a past level, use the later years too: $\ \hat\mu_t = m_t + \frac{V_t}{P_{t+1}}(\hat\mu_{t+1}-a_{t+1})$.

**Learning the two variances.** The surprises are independent, so $\log p(y) = -\tfrac12\sum_t \log 2\pi F_t + v_t^2/F_t$. The code maximises it.

**Result.** The Nile at Aswan, 1871 to 1970. The learned variances are 15,099 and 1,469, the values printed in Durbin and Koopman's *Time Series Analysis by State Space Methods*. Guessing next year's flow from 1891 on, the root mean squared error is 140. "Same as this year" gives 157 and "the average so far" gives 177. The 95% band held 96% of the measurements. The variances were learned from all 100 years, so this comparison helps the filter a little.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/kalman-dark.png">
  <img src="images/kalman-light.png" alt="The estimated level of the Nile falls from about 1,100 to 850 around 1898 and then stays near there." width="620">
</picture>
