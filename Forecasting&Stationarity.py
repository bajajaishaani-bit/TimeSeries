"""03. Forecasting & Seasonality

Enders, Applied Econometric Time Series (4th ed.), Chapter 2 (§2.9–2.13)

Concept:
Notebook 02 fitted ARMA models and checked diagnostics. Now we use them to
forecast, evaluate forecasts honestly on a held-out test set, handle
seasonality with SARIMA, and touch on **structural change** and
forecast combination.

Intuition
A forecast is just the conditional expectation of the difference equation
projected forward. Its accuracy depends on the model's dynamics and on how
far ahead we project. Seasonality adds a recurring pattern that a plain ARMA
misses; structural change breaks the assumption that the same equation holds
throughout the sample.

Math
For an AR(1), the h-step forecast is:

    E_t[y_{t+h}] = a0 * sum_{i=0}^{h-1} a1^i  +  a1^h * y_t

The forecast error variance grows with h — forecasts are fan-shaped, not a
point. SARIMA(p,d,q)(P,D,Q)_s adds seasonal AR/MA terms at lag s:

    (1 - a1 L) (1 - A1 L^s) y_t = e_t"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

np.random.seed(42)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
"""## Step 1 — Load airline passengers and split train/test

We forecast the last 24 months from the first 120. The split is chronological —
never shuffle a time series."""
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
df = pd.read_csv(url, parse_dates=["Month"], index_col="Month")
df.columns = ["passengers"]
s = df["passengers"]

train = s.iloc[:-24]
test = s.iloc[-24:]
print(f"train: {train.index[0].date()} → {train.index[-1].date()}  ({len(train)} obs)")
print(f"test : {test.index[0].date()} → {test.index[-1].date()}  ({len(test)} obs)")

plt.plot(train, label="train")
plt.plot(test, label="test")
plt.title("Train / test split")
plt.legend()
plt.show()
"""## Step 2 — Baseline: seasonal naive forecast

The simplest benchmark: forecast each month equals the same month last year.
Any model must beat this to be worth using."""
# Proper seasonal naive: repeat last 12 observed values
seasonal_naive = pd.Series(
    np.tile(train.iloc[-12:].values, 2),
    index=test.index,
)

print("Seasonal naive — RMSE:", round(rmse(test, seasonal_naive), 2),
      " MAE:", round(mae(test, seasonal_naive), 2))

plt.plot(train, label="train")
plt.plot(test, label="test")
plt.plot(seasonal_naive, label="seasonal naive", ls="--")
plt.title("Seasonal naive baseline")
plt.legend()
plt.show()
"""## Step 3 — SARIMA model

Airline passengers need both a first difference (trend) and a seasonal
difference at lag 12. We fit SARIMA(1,1,1)(1,1,1,12) and forecast the test
window."""
model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12),
    enforce_stationarity=False,
    enforce_invertibility=False,
)
res = model.fit(disp=False)

forecast = res.get_forecast(steps=len(test))
pred_mean = forecast.predicted_mean
conf_int = forecast.conf_int()

print("SARIMA(1,1,1)(1,1,1,12)")
print("  RMSE:", round(rmse(test, pred_mean), 2),
      " MAE:", round(mae(test, pred_mean), 2))
print("  AIC :", round(res.aic, 2))
plt.plot(train, label="train")
plt.plot(test, label="test")
plt.plot(pred_mean, label="SARIMA forecast", ls="--")
plt.fill_between(
    conf_int.index,
    conf_int.iloc[:, 0],
    conf_int.iloc[:, 1],
    color="gray", alpha=0.2, label="95% CI",
)
plt.title("SARIMA forecast vs. actual")
plt.legend()
plt.show()
"""## Step 4 — Compare models

We also fit a plain ARIMA (no seasonality) to show why the seasonal terms
matter."""
plain = ARIMA(train, order=(1, 1, 1)).fit()
plain_pred = plain.get_forecast(steps=len(test)).predicted_mean

comparison = pd.DataFrame({
    "model": ["seasonal naive", "ARIMA(1,1,1)", "SARIMA(1,1,1)(1,1,1,12)"],
    "RMSE": [rmse(test, seasonal_naive), rmse(test, plain_pred), rmse(test, pred_mean)],
    "MAE":  [mae(test, seasonal_naive),  mae(test, plain_pred),  mae(test, pred_mean)],
})
comparison
"""## Step 5 — Enders §2.10: the interest-rate spread

Enders uses the spread between a long and a short interest rate as a
stationary series with persistent AR dynamics. We fetch two FRED series
(10-year and 3-month Treasury), take the spread, and fit an AR model."""
import pandas_datareader.data as web

try:
    dgs10 = web.DataReader("DGS10", "fred", "2000-01-01")["DGS10"]
    dgs3m = web.DataReader("DGS3MO", "fred", "2000-01-01")["DGS3MO"]
    spread = (dgs10 - dgs3m).dropna()
    print(f"Spread: {len(spread)} observations, {spread.index[0].date()} → {spread.index[-1].date()}")
    print(spread.describe().round(3))
except Exception as e:
    print("FRED fetch failed (offline?):", e)
    spread = None
if spread is not None:
    # ADF: spread should be stationary
    adf = adfuller(spread.dropna())
    print(f"ADF on spread: stat = {adf[0]:.3f}, p = {adf[1]:.3f}")

    # Fit AR(2) on the spread (Enders uses an AR model of the spread)
    ar2 = ARIMA(spread, order=(2, 0, 0)).fit()
    print(ar2.summary().tables[1])

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(ar2.resid, lags=20, ax=ax)
    ax.set_title("Residual ACF — AR(2) on interest-rate spread")
    plt.show()
"""## Step 6 — Structural change (brief)

Enders §2.12 warns that parameters can shift mid-sample. A quick visual check:
split the sample and compare AR coefficients on each half. A large change
suggests instability (more rigorous tests come in notebook 07)."""
mid = len(s) // 2
first_half, second_half = s.iloc[:mid], s.iloc[mid:]

for label, series in [("first half", first_half), ("second half", second_half)]:
    res_ar = ARIMA(series.diff().dropna(), order=(1, 0, 0)).fit()
    print(f"{label}: AR(1) coeff = {res_ar.params[1]:.3f}")
"""## Step 7 — Forecast combination (brief)

Enders §2.13: averaging two forecasts reduces error variance. We average
SARIMA and the seasonal naive and check whether RMSE improves."""
combined = (pred_mean.values + seasonal_naive.values) / 2
print("Combined — RMSE:", round(rmse(test, combined), 2),
      " MAE:", round(mae(test, combined), 2))

plt.plot(test, label="test")
plt.plot(pred_mean, label="SARIMA", ls="--")
plt.plot(seasonal_naive, label="seasonal naive", ls="--")
plt.plot(test.index, combined, label="combined", ls=":", lw=2)
plt.title("Forecast combination")
plt.legend()
plt.show()