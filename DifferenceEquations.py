""" 01. Difference Equations

Enders, Applied Econometric Time Series (4th ed.), Chapter 1

Concept
A difference equation expresses a variable as a function of its own lags, time,
and other variables. Time-series econometrics is essentially the estimation of
difference equations with stochastic components.

 Intuition
If we know the "equation of motion" driving a series, we can project it forward.
Chapter 1 builds the machinery: how to *solve* a difference equation, i.e.
express y_t purely in terms of shocks, time, and initial conditions.

 Math
A first-order linear difference equation:

    y_t = a0 + a1 * y_{t-1} + e_t

Solution by iteration (with initial condition y_0):

    y_t = a0 * sum_{i=0}^{t-1} a1^i  +  a1^t * y_0  +  sum_{i=0}^{t-1} a1^i * e_{t-i}

Key result: the time path depends on |a1|.
- |a1| < 1  → convergent
- |a1| > 1  → explosive
- a1 = 1    → random walk (unit root)
- a1 < 0    → oscillatory
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

""" Implementation — reproduce Enders' Figure 1.2

Enders generates 30 random shocks (mean zero) and simulates

    y_t = a1 * y_{t-1} + e_t,   y_0 = 1

for six values of a1: 0.9, 0.5, -0.5, 1.0, 1.2, -1.2.
The thick line in each panel is the homogeneous part a1^t.
"""
# 30 random shocks, mean zero (Enders uses "thirty random numbers")
np.random.seed(0)
eps = np.random.normal(0, 1, 30)

y0 = 1.0
a1_values = [0.9, 0.5, -0.5, 1.0, 1.2, -1.2]

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
axes = axes.ravel()

for ax, a1 in zip(axes, a1_values):
    y = np.empty(31)
    y[0] = y0
    for t in range(1, 31):
        y[t] = a1 * y[t - 1] + eps[t - 1]

    t_axis = np.arange(31)
    ax.plot(t_axis, y, lw=1, label=f"y_t = {a1} y_(t-1) + e_t")
    ax.plot(t_axis, a1 ** t_axis * y0, lw=2, label=f"homogeneous: {a1}^t")
    ax.set_title(f"a1 = {a1}")
    ax.legend(fontsize=8)

plt.suptitle("Convergent and nonconvergent sequences (Enders Fig. 1.2)", y=1.02)
plt.tight_layout()
plt.show()
a0, a1 = 1.0, 0.7
T = 50
eps = np.random.normal(0, 1, T)

# Method 1: iterate
y_iter = np.empty(T + 1)
y_iter[0] = y0
for t in range(1, T + 1):
    y_iter[t] = a0 + a1 * y_iter[t - 1] + eps[t - 1]

# Method 2: closed form (Eq. 1.18)
y_closed = np.empty(T + 1)
y_closed[0] = y0
for t in range(1, T + 1):
    y_closed[t] = (
        a0 * sum(a1 ** i for i in range(t))
        + (a1 ** t) * y0
        + sum((a1 ** i) * eps[t - 1 - i] for i in range(t))
    )

print("Max absolute difference:", np.max(np.abs(y_iter - y_closed)))
""" The homogeneous solution: classification by |a1|

Homogeneous equation:  y_t = a1 * y_{t-1}  →  y_t^h = A * a1^t.

| Condition | Behaviour |
|-----------|-----------|
| 0 < a1 < 1 | direct convergence |
| -1 < a1 < 0 | damped oscillation |
| a1 > 1 | explosive |
| a1 < -1 | explosive oscillation |
| a1 = 1 | unit root (random walk) |
| a1 = -1 | metastable (period-2) |

## Cobweb model (Enders §1.5)

Demand:   d_t = a - γ p_t
Supply:   s_t = b + β p*_t + e_t,   with naive expectations p*_t = p_{t-1}
Equilibrium: s_t = d_t

Substituting gives the price difference equation:

    p_t = (-β/γ) p_{t-1} + (a - b)/γ - e_t/γ

So the dynamics are governed by a1 = -β/γ. Stable if β/γ < 1."""

a, b, gamma, beta = 100, 20, 2.0, 1.0   # beta/gamma = 0.5 → stable
T = 60
eps = np.random.normal(0, 1, T)
p = np.empty(T)
p[0] = 50.0
for t in range(1, T):
    p[t] = (-beta / gamma) * p[t - 1] + (a - b) / gamma - eps[t] / gamma

p_long_run = (a - b) / (gamma + beta)
plt.plot(p, label="price p_t")
plt.axhline(p_long_run, color="red", ls="--", label=f"long-run = {p_long_run:.2f}")
plt.title(f"Cobweb model, β/γ = {beta/gamma:.2f} (stable)")
plt.legend()
plt.show()

# Now make it unstable
beta = 3.0   # beta/gamma = 1.5 > 1
p = np.empty(T)
p[0] = 50.0
for t in range(1, T):
    p[t] = (-beta / gamma) * p[t - 1] + (a - b) / gamma - eps[t] / gamma

plt.plot(p, label="price p_t")
plt.axhline(p_long_run, color="red", ls="--")
plt.title(f"Cobweb model, β/γ = {beta/gamma:.2f} (unstable)")
plt.legend()
plt.show()
