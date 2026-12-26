# Gradient-boosted trees

Code: [`boosting.py`](../src/classical_ml/boosting.py) · Test: [`test_boosting.py`](../tests/test_boosting.py)

**The idea.** Add up many small trees. Each new tree looks at what the sum still gets wrong:

$$F_m(x) = F_{m-1}(x) + \eta \, T_m(x) .$$

**What a tree is fitted to.** The target of row $i$ is minus the slope of the loss at the present prediction. For squared loss that is the error $y_i-F(x_i)$. For the logistic loss it is $y_i-p_i$.

**Where to cut.** A cut sends some rows left and the others right. With $r_i$ the targets, $n_L$ and $n_R$ the counts and $S_L$, $S_R$ the sums, the squared error falls by

$$\frac{S_L^2}{n_L}+\frac{S_R^2}{n_R}-\frac{(S_L+S_R)^2}{n_L+n_R} .$$

Sort each column once, take running sums, and every possible cut is scored in one pass. Cuts between equal values are not allowed.

**What a leaf says.** One Newton step for the rows in it: $\sum r_i / \sum h_i$, where $h_i$ is the curvature of the loss, $1$ for squared loss and $p_i(1-p_i)$ for logistic loss.

**Result.** Digits data, 1,797 images of 8 by 8 pixels: is the digit odd? Over 5 random splits, 150 trees of depth 3 get 98.1% of the unseen images right, exactly as many as scikit-learn. Logistic regression gets 91.6%, because "odd" is not a straight cut through pixel space. scikit-learn's trees fit about 2.6 times faster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/boosting-dark.png">
  <img src="images/boosting-light.png" alt="Accuracy climbs from 88% with one tree to 98.1% with 150 and passes logistic regression at 91.6% after about 10 trees." width="620">
</picture>
