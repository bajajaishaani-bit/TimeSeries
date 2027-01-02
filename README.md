# Time-Series Models in Python

A learning-by-building project: basic Python implementations of time-series
models, following Walter Enders' *Applied Econometric Time Series* (4th ed.),
Chapters 1-4.

I built this while studying time-series econometrics. Each notebook is
self-contained and follows the same structure:

**Concept → Intuition → Math → Implementation → Results → Takeaways**

The goal was to actually code the models I was learning instead of just
reading about them.

## About this repo

I wrote these notebooks while working through Enders' *Applied Econometric
Time Series* during my time-series course in the sixth semester. Most were coded
alongside the readings and lectures, then tidied up and uploaded together recently, when I went back to the material. 

## Notebooks

| # | Notebook | Chapter | What it covers |
|---|----------|---------|----------------|
| 01 | [Difference Equations](notebooks/01_difference_equations.ipynb) | 1 | Iteration, homogeneous & particular solutions, cobweb model |
| 02 | [ARMA Models](notebooks/02_arma_models.ipynb) | 2 | ARMA(p,q), stationarity, ACF/PACF, Box–Jenkins selection |
| 03 | [Forecasting & Seasonality](notebooks/03_forecasting_and_seasonality.ipynb) | 2 | Train/test forecasting, SARIMA, interest-rate spread, forecast combination |
| 04 | [ARCH & GARCH](notebooks/04_arch_garch.ipynb) | 3 | Volatility clustering, ARCH/GARCH, ARCH-M, MLE |
| 05 | [GARCH Risk & Multivariate](notebooks/05_garch_risk_and_multivariate.ipynb) | 3 | Value-at-Risk, NYSE 100 index |
| 06 | [Trends & Unit Roots](notebooks/06_trends_and_unit_roots.ipynb) | 4 | Deterministic vs. stochastic trends, detrending, spurious regression |

## Setup

```bash
pip install -r requirements.txt
