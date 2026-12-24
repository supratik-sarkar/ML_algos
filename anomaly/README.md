# Finding anomalies

Twenty ways to find anomalies in series and tables, compared on data where the anomalies are known. The detectors are from October 2025 and use scikit-learn and statsmodels. The comparison and the tests are from December 2026.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/images/series-dark.png">
  <img src="../docs/images/series-light.png" alt="Dot chart of average precision. Removing the daily rhythm first scores 0.97. Simple distances from the median or mean reach 0.89 and 0.88. Isolation forest and three other learned detectors stay below 0.3." width="620">
</picture>

- **Know the rhythm first.** In a series with a daily rhythm, removing that rhythm (STL) finds the spikes: average precision 0.97.
- **Learned detectors do worse here, for a reason.** They look at each hour together with four earlier hours. One spike then makes five rows look strange, and only one of them is right. They stay between 0.21 and 0.27.
- **One setting can break a good method.** In tables, local outlier factor with 20 neighbours scores 0.02, no better than guessing. The 30 anomalies sit close together and look normal to each other. With 40 neighbours it scores 1.00.

Average precision is 1 when every anomaly is ranked above every normal point. Guessing gives 0.03. The data are 20 made-up sets of each kind, with large spikes; real anomalies are harder. All numbers are in [`results.json`](results.json), written by `compare.py --sets 20 --save`.

`make anomaly` runs a shorter comparison. [`anomaly_runner_v2.ipynb`](anomaly_runner_v2.ipynb) is the 2025 notebook on public data. It needs a network connection and was not run again.
