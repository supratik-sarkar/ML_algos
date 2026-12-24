# Linear regression, 2022

The first file in this repository: a straight line through one year of daily Apple share prices, worked out by hand in a [notebook](linreg_Aug2021.ipynb). `AAPL.xlsx` holds the prices from August 2020 to August 2021.

The slope (0.0688 a day) and the intercept are correct: [`Ridge(penalty=0)`](../src/classical_ml/linear.py) gives the same line. The goodness of fit is not quite right. The notebook compares the spread of 1,000 evenly spaced points on the line with the spread of the prices and gets R² = 0.531. Measured on the 253 real days it is 0.541. The notebook also warns that its R² can exceed 1; the usual definition cannot.
