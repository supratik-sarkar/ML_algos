# Logistic regression and four optimisers

Code: [`logistic.py`](../src/classical_ml/logistic.py), [`optimisers.py`](../src/classical_ml/optimisers.py) · Test: [`test_logistic.py`](../tests/test_logistic.py)

**The problem.** Give the probability $p_i = \sigma(x_i^\top w)$ that row $i$ has label 1, with $\sigma(z) = 1/(1+e^{-z})$. Minimise

$$f(w) = \sum_i \log(1+e^{z_i}) - y_i z_i + \tfrac{\lambda}{2}\lVert w\rVert^2, \qquad z_i = x_i^\top w .$$

It has one minimum and no closed form, so an optimiser has to walk there:

$$\nabla f = X^\top(p-y) + \lambda w, \qquad \nabla^2 f = X^\top \mathrm{diag}\big(p(1-p)\big)X + \lambda I .$$

| Optimiser | One step | Uses |
|---|---|---|
| Gradient | $w - \eta \nabla f$ with $\eta = 1/L$, where $L$ is the largest possible curvature | slope |
| With momentum | the same step from a point further along the last move (Nesterov); the momentum is dropped when it points uphill | slope |
| L-BFGS | $w - B\nabla f$, where $B$ approximates the inverse curvature from the last 10 steps | slope, remembered |
| Newton | $w - (\nabla^2 f)^{-1}\nabla f$ | slope and curvature |

L-BFGS and Newton halve a step that does not go down far enough (Armijo's rule). Close to the minimum the decrease drowns in rounding error, and there the slope decides instead.

**Result.** Breast cancer data, 569 samples, 30 measurements. Steps until the loss is within a millionth of the best: Newton 8, L-BFGS 25, momentum 394. Plain gradient steps do not get there in 3,000.

Newton is also the fastest here, because solving a 31 by 31 system is cheap. That work grows with the cube of the number of columns. With thousands of columns, L-BFGS is the better choice.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/logistic-dark.png">
  <img src="images/logistic-light.png" alt="Newton and L-BFGS reach a millionth in under 30 steps. Momentum is at 1 in 10,000 after 300 steps, plain gradient steps at 1 in 14." width="620">
</picture>
