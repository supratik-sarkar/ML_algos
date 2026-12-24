# Ridge regression

Code: [`linear.py`](../src/classical_ml/linear.py) · Test: [`test_linear.py`](../tests/test_linear.py)

**The problem.** Predict $y$ from the columns of $X$ with weights $w$. Both are centred first, so the intercept takes care of itself. Large weights are often a sign of fitting noise, so they cost something:

$$\min_w \ \lVert y - Xw\rVert^2 + \lambda \lVert w \rVert^2 .$$

**The solution.** Write $X = U S V^\top$ (singular value decomposition). Then

$$w = V \, \mathrm{diag}\!\left(\frac{s_i}{s_i^2+\lambda}\right) U^\top y .$$

Directions in which the data vary little (small $s_i$) are damped most. With $\lambda=0$ this is least squares. The code never forms $X^\top X$, because that would square the condition number and lose half of the digits.

**Leave-one-out for free.** The prediction for the training rows is $\hat y = Hy$. The diagonal of $H$, plus $1/n$ for the intercept, is the leverage $h_i$: how much a row pulls its own prediction. The error on row $i$ of a model that never saw row $i$ is exactly

$$\frac{y_i-\hat y_i}{1-h_i} .$$

One fit gives all $n$ errors. A test compares this with 40 real refits.

**Result.** Diabetes data, 442 patients. The best penalty gives an error of 54.77 and no penalty gives 54.79, so on these data the penalty hardly matters. Always guessing the average gives 77.18. scikit-learn's `RidgeCV` picks the same penalty. The formula takes 0.1 ms, refitting 442 times about 40 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/linear-dark.png">
  <img src="images/linear-light.png" alt="The leave-one-out error is flat near 55 for penalties up to 100 and then climbs to 73." width="620">
</picture>
