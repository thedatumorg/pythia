"""GARCH(p, q) and ARCH(p) models of conditional variance.

The series is modelled as ``y_t = sigma_t * v_t`` with ``v_t`` i.i.d. standard normal and

    sigma_t^2 = w + sum_i a_i y_{t-i}^2 + sum_j b_j sigma_{t-j}^2,

fitted by Gaussian maximum likelihood (SLSQP; w, a_i, b_j >= 0 and sum a_i + sum b_j <= 1).

The point "forecast" of a zero-mean volatility model is a single simulated path
``v_t * sigma_t`` (seeded, so it is reproducible); for ARCH the pipeline uses the mean
of the process, i.e. zeros. These models describe variance, not level, and are
included as volatility baselines.

References
----------
Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the
    variance of United Kingdom inflation. Econometrica, 50(4), 987-1007.
Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity.
    Journal of Econometrics, 31(3), 307-327.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

__all__ = ["GARCH", "ARCH"]

SEED = 1


def _conditional_variance(params, x, p, q):
    w, a, b = params[0], params[1:p + 1], params[p + 1:]
    s2 = np.full(len(x), np.nan)
    s2[0] = np.var(x)
    for t in range(max(p, q), len(x)):
        value = w + np.nansum(a[::-1] * x[t - p:t] ** 2)
        if q:
            value += np.nansum(b[::-1] * s2[t - q:t])
        s2[t] = value
    return s2


def _neg_loglik(params, x, p, q):
    s2 = _conditional_variance(params, x, p, q)
    z = x - np.nanmean(x)
    nll = 0
    for t in range(max(p, q), len(z)):
        if s2[t] == 0:
            s2[t] = 1e-10
        nll = nll - 0.5 * (np.log(2 * np.pi) + np.log(s2[t]) + z[t] ** 2 / s2[t])
    return -nll


class GARCH:
    """GARCH(p, q) volatility model with a seeded simulated point path."""

    def __init__(self, p: int = 1, q: int = 1):
        self.p, self.q = p, q

    def _fit(self, x):
        p, q = self.p, self.q
        x0 = np.repeat(0.1, p + q + 1)
        res = minimize(_neg_loglik, x0, args=(x, p, q), method="SLSQP",
                       bounds=((0, None),) * len(x0),
                       constraints={"type": "ineq", "fun": lambda v: 1 - v[1:].sum()})
        params = res.x
        s2 = _conditional_variance(params, x, p, q)
        return params, x[-p:], s2[-q:]

    def _simulate(self, params, last_y, last_s2, h):
        p, q = self.p, self.q
        w, a, b = params[0], params[1:p + 1], params[p + 1:]
        rng = np.random.RandomState(SEED)
        ys = np.full(h + p, np.nan)
        s2 = np.full(h + q, np.nan)
        ys[:p] = last_y
        if q:
            s2[:q] = last_s2
        for k in range(h):
            shock = rng.normal(loc=0, scale=1)
            var = w + np.nansum(a[::-1] * ys[k:p + k] ** 2)
            if q:
                var += np.nansum(b[::-1] * s2[k:q + k])
            ys[p + k] = shock * np.sqrt(var)
            s2[q + k] = var
        return ys[-h:], s2[-h:]

    def fit(self, y):
        self.params_, self._last_y, self._last_s2 = self._fit(np.asarray(y, dtype=float).ravel())
        return self

    def forecast(self, y, h: int) -> np.ndarray:
        """Fit on ``y`` and return an ``h``-step simulated path."""
        params, last_y, last_s2 = self._fit(np.asarray(y, dtype=float).ravel())
        return self._simulate(params, last_y, last_s2, h)[0]


class ARCH(GARCH):
    """ARCH(p) model; the point forecast is the process mean (zero)."""

    def __init__(self, p: int = 1):
        super().__init__(p=p, q=0)

    def forecast(self, y, h: int) -> np.ndarray:
        return np.zeros(h, dtype=float)
