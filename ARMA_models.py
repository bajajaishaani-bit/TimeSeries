"""# 02 — ARMA Models

**Enders, Applied Econometric Time Series (4th ed.), Chapter 2**

## Concept
Chapter 1 dealt with deterministic difference equations. Chapter 2 adds
stochastic components: an ARMA(p, q) model describes a stationary series as a
function of its own lags (AR) and current/past shocks (MA).

## Intuition
Most economic series, once detrended, fluctuate around a mean. ARMA models
capture the *short-run dynamics* — how a shock today propagates into the future
(MA part) and how the series reverts toward its mean (AR part). The ACF and
PACF are the diagnostic tools that tell us which (p, q) to pick.

## Math
ARMA(p, q):

    y_t = a0 + sum_{i=1}^{p} a_i y_{t-i} + e_t + sum_{j=1}^{q} b_j e_{t-j}

Stationarity requires the roots of the AR characteristic equation
(1 - a1 z - ... - ap z^p = 0) to lie outside the unit circle.

Diagnostics:
- **ACF** (autocorrelation function) — correlation of y_t with y_{t-k}
- **PACF** (partial autocorrelation) — correlation after controlling for lags 1..k-1

Box–Jenkins selection rule of thumb:
- AR(p): ACF decays gradually, PACF cuts off after lag p
- MA(q): ACF cuts off after lag q, PACF decays gradually
- ARMA(p,q): both decay gradually"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

np.random.seed(42)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
"""Step 1 — Simulate an AR(1) and read its ACF/PACF

Start with the textbook case: y_t = 0.7 y_{t-1} + e_t.

Theory says: ACF decays geometrically (0.7^k), PACF cuts off after lag 1.
Let's confirm."""
T = 500
eps = np.random.normal(0, 1, T)
y = np.empty(T)
y[0] = eps[0]
for t in range(1, T):
    y[t] = 0.7 * y[t - 1] + eps[t]

y = pd.Series(y)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(y, lags=20, ax=axes[0])
plot_pacf(y, lags=20, ax=axes[1], method="ywm")
axes[0].set_title("AR(1) with a1 = 0.7 — ACF")
axes[1].set_title("AR(1) with a1 = 0.7 — PACF")
plt.tight_layout()
plt.show()

print("Theoretical ACF at lag k = 0.7^k:")
print("  lag 1:", round(0.7**1, 3), " lag 2:", round(0.7**2, 3), " lag 3:", round(0.7**3, 3))
"""## Step 2 — Simulate an MA(1) and read its ACF/PACF

Now y_t = e_t + 0.6 e_{t-1}.

Theory: ACF cuts off after lag 1, PACF decays gradually."""
eps = np.random.normal(0, 1, T + 1)
y_ma = pd.Series([eps[t] + 0.6 * eps[t - 1] for t in range(1, T + 1)])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(y_ma, lags=20, ax=axes[0])
plot_pacf(y_ma, lags=20, ax=axes[1], method="ywm")
axes[0].set_title("MA(1) with b1 = 0.6 — ACF")
axes[1].set_title("MA(1) with b1 = 0.6 — PACF")
plt.tight_layout()
plt.show()
"""## Step 3 — Real data: airline passengers

The classic Box–Jenkins dataset — monthly airline passengers, 1949–1960.
A series with trend and seasonality is **not stationary**; Box–Jenkins
prescribes differencing until it is. Let's look at the raw series first."""
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
df = pd.read_csv(url, parse_dates=["Month"], index_col="Month")
df.columns = ["passengers"]
s = df["passengers"]

s.plot(title="Airline passengers (raw)")
plt.ylabel("thousands of passengers")
plt.show()

print("ADF test on raw series:")
result = adfuller(s.dropna())
print(f"  ADF statistic = {result[0]:.3f}")
print(f"  p-value       = {result[1]:.3f}")
print("  → fail to reject unit root: series is non-stationary" if result[1] > 0.05
      else "  → reject unit root: series is stationary")
"""## Step 4 — Difference to achieve stationarity

Apply a first difference (and later a seasonal difference) until the ADF test
rejects the unit root."""
s_diff = s.diff().dropna()
s_diff.plot(title="First difference of airline passengers")
plt.show()

result = adfuller(s_diff)
print(f"ADF on first difference: stat = {result[0]:.3f}, p = {result[1]:.3f}")

s_seasonal = s.diff().diff(12).dropna()
result2 = adfuller(s_seasonal)
print(f"ADF after first + seasonal (12) difference: stat = {result2[0]:.3f}, p = {result2[1]:.3f}")
"""## Step 5 — ACF and PACF of the differenced series

Now we read the ACF/PACF to pick candidate (p, q) orders."""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(s_diff, lags=24, ax=axes[0])
plot_pacf(s_diff, lags=24, ax=axes[1], method="ywm")
axes[0].set_title("ACF — first-differenced passengers")
axes[1].set_title("PACF — first-differenced passengers")
plt.tight_layout()
plt.show()
"""## Step 6 — Fit ARMA models and compare by AIC

We fit a few candidates on the differenced series and compare AIC/BIC.
Lower is better. (This is a *stationary* model in differences — in notebook 03
we add seasonality and proper forecasting.)"""
models = {
    "AR(1)":       ARIMA(s_diff, order=(1, 0, 0)),
    "AR(2)":       ARIMA(s_diff, order=(2, 0, 0)),
    "MA(1)":       ARIMA(s_diff, order=(0, 0, 1)),
    "ARMA(1,1)":   ARIMA(s_diff, order=(1, 0, 1)),
    "ARMA(2,1)":   ARIMA(s_diff, order=(2, 0, 1)),
}

rows = []
for name, mod in models.items():
    res = mod.fit()
    rows.append({"model": name, "AIC": res.aic, "BIC": res.bic})

results = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
results
"""## Step 7 — Residual diagnostics

A well-specified model should leave residuals that look like white noise:
no significant autocorrelation. We inspect the ACF of the residuals of the
best model (and run a Ljung–Box test)."""
from statsmodels.stats.diagnostic import acorr_ljungbox

best_name = results.iloc[0]["model"]
best_model = models[best_name].fit()
resid = best_model.resid

fig, ax = plt.subplots(figsize=(10, 4))
plot_acf(resid, lags=20, ax=ax)
ax.set_title(f"Residual ACF — {best_name}")
plt.show()

lb = acorr_ljungbox(resid, lags=[10], return_df=True)
print(lb)
print("If p-value > 0.05 → residuals consistent with white noise.")

