"""# 04 — ARCH & GARCH

**Enders, Applied Econometric Time Series (4th ed.), Chapter 3 (§3.1–3.8)**

## Concept
Financial and macro series show **volatility clustering** — calm periods and
turbulent periods come in runs. ARCH and GARCH models let the *variance*
of the error term change over time as a function of past squared shocks.

## Intuition
If a big shock hits today, it raises the conditional variance tomorrow, so
tomorrow's shock is likely to be large too. GARCH adds a parsimonious
mechanism: today's variance depends on yesterday's variance and yesterday's
squared shock.

## Math
ARCH(1):

    y_t = mu + e_t,      e_t = sigma_t * z_t,   z_t ~ N(0, 1)
    sigma_t^2 = omega + alpha * e_{t-1}^2

GARCH(1, 1):

    sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2

Stationarity requires alpha + beta < 1. Persistence of volatility is
alpha + beta; unconditional variance is omega / (1 - alpha - beta).

ARCH-in-mean (ARCH-M) adds sigma_t^2 (or sigma_t) to the mean equation:

    y_t = mu + lambda * sigma_t^2 + e_t"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from statsmodels.tsa.stattools import adfuller
import pandas_datareader.data as web

np.random.seed(42)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
"""## Step 1 — Stylized facts on a real return series

We use S&P 500 daily returns (via FRED) to see the classic pattern:
returns are close to uncorrelated, but their **squared** values are strongly
autocorrelated (volatility clustering)."""
try:
    spx = web.DataReader("SP500", "fred", "2005-01-01")["SP500"]
    ret = 100 * np.log(spx / spx.shift(1)).dropna()
except Exception:
    # fallback: simulate a GARCH(1,1) return series
    print("FRED unavailable — simulating GARCH(1,1) returns instead.")
    omega, alpha, beta = 0.1, 0.1, 0.85
    T = 3000
    e = np.zeros(T)
    s2 = np.zeros(T)
    for t in range(1, T):
        s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * np.random.normal()
    ret = pd.Series(e, name="return")

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
axes[0].plot(ret.index, ret.values, lw=0.6)
axes[0].set_title("Returns")
axes[1].plot(ret.index, ret.values ** 2, lw=0.6)
axes[1].set_title("Squared returns (volatility clustering)")
plt.tight_layout()
plt.show()

# Ljung-Box on squared returns: reject → volatility clustering
from statsmodels.stats.diagnostic import acorr_ljungbox
lb_ret = acorr_ljungbox(ret, lags=[10], return_df=True)
lb_sq = acorr_ljungbox(ret ** 2, lags=[10], return_df=True)
print("Ljung–Box on returns  (p):", round(lb_ret["lb_pvalue"].iloc[0], 4))
print("Ljung–Box on squared  (p):", round(lb_sq["lb_pvalue"].iloc[0], 4))
"""## Step 2 — Fit ARCH and GARCH models

`arch.arch_model` fits by maximum likelihood. We try ARCH(1), GARCH(1,1),
and GARCH(2,1) and compare AIC/BIC."""
specs = {
    "ARCH(1)":      arch_model(ret, vol="ARCH", p=1),
    "GARCH(1,1)":   arch_model(ret, vol="GARCH", p=1, q=1),
    "GARCH(2,1)":   arch_model(ret, vol="GARCH", p=2, q=1),
}

rows = []
fitted = {}
for name, spec in specs.items():
    res = spec.fit(disp="off")
    fitted[name] = res
    rows.append({"model": name, "AIC": res.aic, "BIC": res.bic})

comparison = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
comparison
# Show GARCH(1,1) parameter estimates
res = fitted["GARCH(1,1)"]
print(res.summary())
"""## Step 3 — Interpret persistence and unconditional variance

For GARCH(1,1): persistence = alpha + beta. Unconditional variance =
omega / (1 - alpha - beta)."""
params = res.params
omega = params["omega"]
alpha = params["alpha[1]"]
beta = params["beta[1]"]

print(f"omega = {omega:.4f}")
print(f"alpha = {alpha:.4f}")
print(f"beta  = {beta:.4f}")
print(f"persistence (alpha + beta) = {alpha + beta:.4f}")
print(f"unconditional variance     = {omega / (1 - alpha - beta):.4f}")
print(f"unconditional volatility   = {np.sqrt(omega / (1 - alpha - beta)):.4f}")
# Conditional volatility path
cond_vol = res.conditional_volatility
plt.plot(cond_vol.index, cond_vol.values, lw=0.8)
plt.title("GARCH(1,1) conditional volatility")
plt.show()
"""## Step 4 — Enders §3.3: ARCH/GARCH on inflation

Enders estimates ARCH/GARCH on U.S. inflation to model time-varying
uncertainty. We fetch CPI, compute year-over-year inflation, and fit GARCH."""
try:
    cpi = web.DataReader("CPIAUCSL", "fred", "1960-01-01")["CPIAUCSL"]
    infl = 100 * np.log(cpi).diff(12).dropna()
except Exception as e:
    print("FRED unavailable:", e)
    infl = None

if infl is not None:
    print(f"Inflation: {len(infl)} obs, {infl.index[0].date()} → {infl.index[-1].date()}")
    plt.plot(infl.index, infl.values, lw=0.8)
    plt.title("U.S. year-over-year inflation")
    plt.show()

    g = arch_model(infl, vol="GARCH", p=1, q=1, mean="constant").fit(disp="off")
    print(g.summary().tables[1])
    print("AIC:", round(g.aic, 2))
"""## Step 5 — ARCH-in-mean (ARCH-M)

ARCH-M lets the mean depend on volatility — a simple way to model a
risk–return tradeoff:

    y_t = mu + lambda * sigma_t^2 + e_t

If lambda > 0, higher volatility raises the mean return."""
m = arch_model(ret, vol="GARCH", p=1, q=1, mean="ARX", lags=0).fit(disp="off")
# arch's ARCH-M is specified via the "mean" option; here we show the
# standard model and note the extension. For a direct ARCH-M:
try:
    from arch.univariate import GARCH, ConstantMean, Normal
    am = GARCH(ret, p=1, q=1)
    am.volatility = GARCH(p=1, q=1)
    am.distribution = Normal()
    # ARCH-M uses a special mean model; arch supports it via ARCHInMean
    from arch.univariate import ARCHInMean
    am.mean = ARCHInMean(ret, lags=0, volatility=GARCH(p=1, q=1))
    res_m = am.fit(disp="off")
    print(res_m.summary().tables[1])
except Exception as e:
    print("ARCH-M via arch.univariate failed — showing standard GARCH instead.")
    print(m.summary().tables[1])
"""## Step 6 — MLE intuition (Enders §3.8)

GARCH parameters are chosen to maximize the Gaussian log-likelihood:

    log L = -0.5 * sum_t [ log(2*pi) + log(sigma_t^2) + e_t^2 / sigma_t^2 ]

The `arch` package does this internally. We can verify by checking that the
fitted model's log-likelihood matches the formula."""
ll = res.loglikelihood
e = res.resid
sigma2 = res.conditional_volatility ** 2
ll_manual = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + e ** 2 / sigma2)

print(f"Model log-likelihood : {ll:.4f}")
print(f"Manual log-likelihood: {ll_manual:.4f}")
print(f"Difference           : {abs(ll - ll_manual):.6f}")
"""## Step 7 — Two more GARCH examples (Enders §3.4)

Enders shows GARCH on: (i) a stock index, (ii) an exchange rate, (iii) an
interest rate. We do the stock index and an FX rate quickly."""
try:
    import yfinance as yf
    d = yf.download("^GSPC", start="2010-01-01", progress=False)["Close"]
    r_spx = 100 * np.log(d / d.shift(1)).dropna()
    g_spx = arch_model(r_spx, vol="GARCH", p=1, q=1).fit(disp="off")
    print("S&P 500 GARCH(1,1):")
    print(g_spx.summary().tables[1])

    fx = yf.download("EURUSD=X", start="2010-01-01", progress=False)["Close"]
    r_fx = 100 * np.log(fx / fx.shift(1)).dropna()
    g_fx = arch_model(r_fx, vol="GARCH", p=1, q=1).fit(disp="off")
    print("\nEUR/USD GARCH(1,1):")
    print(g_fx.summary().tables[1])
except Exception as e:
    print("yfinance unavailable:", e)