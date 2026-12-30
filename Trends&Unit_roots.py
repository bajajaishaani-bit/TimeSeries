"""# 06 — Trends & Unit Roots

**Enders, Applied Econometric Time Series (4th ed.), Chapter 4 (§4.1–4.3)**

## Concept
A series can trend in two very different ways. A **deterministic trend** is a
function of time (e.g. y_t = a + b*t + e_t). A **stochastic trend** is a random
walk whose shocks are permanent (y_t = y_{t-1} + e_t). Which one you have
determines how you detrend, how you forecast, and whether standard regression
inference is valid.

## Intuition
If you regress one random walk on another, you get spurious correlation — the
classic "spurious regression" problem. The residuals of such a regression still
contain a unit root, so the t-statistics are misleading.

## Math
Unit-root test regression (Dickey–Fuller):

    Δy_t = a0 + γ y_{t-1} + e_t

The null is γ = 0 (unit root). The t-statistic on γ follows the **Dickey–Fuller
distribution**, not the standard t — its critical values are shifted left.

Detrending:
- Deterministic trend → regress y on time, keep residuals (stationary).
- Stochastic trend → difference the series (Δy_t is stationary)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

np.random.seed(42)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
"""## Step 1 — Deterministic vs. stochastic trend

Simulate both and look at them side by side. The deterministic trend reverts
to its trend line after a shock; the random walk does not — its shocks are
permanent."""
T = 200
t = np.arange(T)

# Deterministic trend: y = 1 + 0.5t + e
det = 1 + 0.5 * t + np.random.normal(0, 1, T)

# Stochastic trend: y_t = y_{t-1} + e
rw = np.cumsum(np.random.normal(0, 1, T))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(det, label="deterministic trend")
axes[0].plot(1 + 0.5 * t, ls="--", color="red", label="trend line")
axes[0].set_title("Deterministic trend")
axes[0].legend()

axes[1].plot(rw, label="random walk")
axes[1].set_title("Stochastic trend (unit root)")
axes[1].legend()

plt.tight_layout()
plt.show()
"""## Step 2 — Removing the trend

Two approaches:

1. **Detrend by regression** — regress y on a constant and time, keep residuals.
   This is correct only if the trend is deterministic.
2. **Differencing** — Δy_t removes a stochastic trend.

We apply both and check stationarity with ADF. Detrending a random walk leaves
a unit root; differencing removes it."""
# Detrend the deterministic series by regression
X = np.column_stack([np.ones(T), t])
beta = np.linalg.lstsq(X, det, rcond=None)[0]
det_resid = det - X @ beta

# Detrend the random walk by regression
beta_rw = np.linalg.lstsq(X, rw, rcond=None)[0]
rw_detrended = rw - X @ beta_rw

# Difference the random walk
rw_diff = np.diff(rw)

def adf_p(x):
    return adfuller(x)[1]

print("ADF p-values (H0: unit root):")
print(f"  deterministic series, detrended : {adf_p(det_resid):.4f}")
print(f"  random walk, detrended          : {adf_p(rw_detrended):.4f}")
print(f"  random walk, differenced        : {adf_p(rw_diff):.4f}")
"""## Step 3 — Unit roots and regression residuals (spurious regression)

Regress one independent random walk on another. Even though they are unrelated,
the t-statistic will often look "significant" — this is spurious regression.
Enders §4.3 shows the residuals of such a regression still contain a unit root.

We demonstrate the spurious regression and check the residual with ADF."""
rw1 = np.cumsum(np.random.normal(0, 1, T))
rw2 = np.cumsum(np.random.normal(0, 1, T))

X_sp = sm.add_constant(rw1)
ols = sm.OLS(rw2, X_sp).fit()
print("Spurious regression: rw2 on rw1")
print(f"  slope = {ols.params[1]:.3f},  t = {ols.tvalues[1]:.3f},  R² = {ols.rsquared:.3f}")
print(f"  ADF p-value on residuals = {adfuller(ols.resid)[1]:.4f}")
print("  → residuals still have a unit root, so the regression is spurious.")
