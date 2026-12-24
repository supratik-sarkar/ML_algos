# k-means and Gaussian mixtures

Code: [`mixture.py`](../src/classical_ml/mixture.py) · Test: [`test_mixture.py`](../tests/test_mixture.py)

**k-means** puts each point with its nearest centre, moves each centre to the average of its points, and repeats. It starts from centres that are far apart: each new one is drawn with a probability proportional to the squared distance from those already chosen (k-means++). It can only see round groups of similar size.

**A mixture** lets each group have its own shape $\Sigma_j$ and weight $\pi_j$:

$$p(x) = \sum_j \pi_j \, \mathcal N(x \mid \mu_j, \Sigma_j) .$$

Nobody says which point belongs to which group. Expectation-maximisation alternates two easy steps:

- Share out each point: $\ r_{ij} = \pi_j \mathcal N(x_i\mid\mu_j,\Sigma_j) \big/ \sum_l \pi_l \mathcal N(x_i\mid\mu_l,\Sigma_l)$.
- Refit each group with those shares as weights: $\ \mu_j = \sum_i r_{ij}x_i / \sum_i r_{ij}$, and likewise $\pi_j$ and $\Sigma_j$.

The likelihood never falls, and a test checks that. The sums are done with logarithms, so far-away points do not become $0/0$. A small number on the diagonal of $\Sigma_j$ stops a group from shrinking onto a single point.

**How many groups?** The Bayesian information criterion charges $\log n$ for each free number. The smallest value wins.

**Result.** Wine data: 178 bottles, 4 of the 13 measurements, picked by hand. The criterion chooses 3 groups, and there are 3 growers. Agreement with the growers (adjusted Rand index, 1 is perfect, 0 is chance) is 0.91 for the mixture and 0.85 for k-means. scikit-learn gives the same two numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mixture-dark.png">
  <img src="images/mixture-light.png" alt="Bottles from three growers in two of the four measurements. Three ellipses, found without knowing the growers, cover them." width="620">
</picture>
