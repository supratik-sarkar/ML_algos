# Gaussian process

Code: [`gaussian_process.py`](../src/classical_ml/gaussian_process.py) · Test: [`test_gaussian_process.py`](../tests/test_gaussian_process.py)

**The idea.** Do not choose a formula for the curve. Say how similar the outputs at two inputs should be, with a kernel $k(x,x')$, and let the data do the rest. This page adds three kernels: a slow trend, a quicker wiggle and a yearly pattern that may drift,

$$k_\text{smooth} = h^2 e^{-\frac{(x-x')^2}{2\ell^2}}, \qquad k_\text{season} = h^2 e^{-\frac{2\sin^2(\pi (x-x')/P)}{\ell^2}}\, e^{-\frac{(x-x')^2}{2m^2}} .$$

**Predicting.** With $K$ the kernel between the known inputs, plus noise $\sigma^2$ on the diagonal, and $k_*$ the kernel to a new input:

$$\text{mean} = k_*^\top K^{-1} y, \qquad \text{variance} = k(x_*,x_*) + \sigma^2 - k_*^\top K^{-1} k_* .$$

The code factors $K = LL^\top$ once and never inverts it to predict.

**Learning the settings.** The heights, lengths and noise maximise how likely the data are:

$$\log p(y) = -\tfrac12 y^\top K^{-1} y - \sum_i \log L_{ii} - \tfrac n2 \log 2\pi, \qquad
\frac{\partial \log p}{\partial \theta} = \tfrac12 \mathrm{tr}\!\left[(\alpha\alpha^\top - K^{-1})\frac{\partial K}{\partial\theta}\right],\ \alpha = K^{-1}y .$$

The [L-BFGS written for logistic regression](logistic.md) climbs it.

**Result, with a warning in it.** Monthly carbon dioxide at Mauna Loa, learned until 1991 and judged on the ten years after. The average error is 1.6 ppm. Exponential smoothing from statsmodels also has 1.6. Repeating the last year is off by 7.9.

The 95% band held only **37%** of the measurements. The band is right only if the kernel is right, and the growth in the 1990s was slower than this kernel expects. A model that looks good on its own data can still be too sure of itself.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gaussian_process-dark.png">
  <img src="images/gaussian_process-light.png" alt="The forecast follows the yearly pattern but rises a little too fast. After 1993 many measurements lie below its band." width="620">
</picture>
