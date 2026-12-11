"""Intermittent-demand forecasters: Croston, ADIDA and IMAPA.

All three build on simple exponential smoothing (SES) and return a flat point
forecast (the expected demand per period).

References
----------
Croston, J. D. (1972). Forecasting and stock control for intermittent demands.
    Operational Research Quarterly, 23(3), 289-303.
Nikolopoulos, K., Syntetos, A. A., Boylan, J. E., Petropoulos, F., & Assimakopoulos, V.
    (2011). An aggregate-disaggregate intermittent demand approach (ADIDA) to forecasting.
    Journal of the Operational Research Society, 62(3), 544-554.
Petropoulos, F., & Kourentzes, N. (2015). Forecast combinations for intermittent demand.
    Journal of the Operational Research Society, 66(6), 914-924.  (IMAPA)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

__all__ = ["Croston", "ADIDA", "IMAPA", "ses_next", "ses_optimal_next"]

# smoothing-parameter search range for the optimised SES used by ADIDA / IMAPA
SES_ALPHA_BOUNDS = (0.1, 0.3)
CROSTON_ALPHA = 0.1


def _ses_sse(alpha: float, x: np.ndarray) -> float:
    """Sum of squared one-step SES errors, with the level initialised at ``x[0]``."""
    level = x[0]
    sse = 0.0
    for t in range(1, len(x)):
        level = alpha * x[t - 1] + (1 - alpha) * level
        sse += (x[t] - level) ** 2
    return sse


def ses_next(x: np.ndarray, alpha: float) -> float:
    """One-step-ahead SES forecast of ``x`` (level initialised at ``x[0]``)."""
    level = x[0]
    for t in range(1, len(x)):
        level = alpha * x[t - 1] + (1 - alpha) * level
    return alpha * x[-1] + (1 - alpha) * level


def ses_optimal_next(x: np.ndarray, bounds=SES_ALPHA_BOUNDS) -> float:
    """One-step-ahead SES forecast with ``alpha`` chosen by least squares within ``bounds``."""
    alpha = minimize_scalar(_ses_sse, bounds=bounds, args=(x,)).x
    return ses_next(x, alpha)


def _inter_demand_intervals(y: np.ndarray) -> np.ndarray:
    """Number of periods between consecutive non-zero observations (the first counted from the start)."""
    idx = np.flatnonzero(y != 0)
    return np.diff(idx + 1, prepend=0).astype(y.dtype)


def _aggregate(y: np.ndarray, level: int) -> np.ndarray:
    """Sums over non-overlapping blocks of ``level`` periods, aligned to the end of the series."""
    y = y[len(y) % level:]
    return y.reshape(-1, level).sum(axis=1)


def _aggregated_ses(y: np.ndarray, level: int) -> float:
    """Per-period forecast from optimised SES on the series aggregated into blocks of ``level``."""
    return ses_optimal_next(_aggregate(y, level)) / level


class _FlatForecaster:
    """Shared interface: ``fit(y)`` then ``predict(h)`` -> array of ``h`` identical values."""

    def _point(self, y: np.ndarray) -> float:
        raise NotImplementedError

    def fit(self, y):
        y = np.asarray(y, dtype=float).ravel()
        self.forecast_ = float(self._point(y))
        return self

    def predict(self, h: int) -> np.ndarray:
        return np.full(h, self.forecast_, dtype=float)


class Croston(_FlatForecaster):
    """Croston's method: SES (alpha = 0.1) on demand sizes and on inter-demand intervals.

    The forecast is the smoothed demand size divided by the smoothed interval. With no
    positive demand the last observation is repeated.
    """

    def __init__(self, alpha: float = CROSTON_ALPHA):
        self.alpha = alpha

    def _point(self, y):
        sizes = y[y > 0]
        if not sizes.size:
            return y[-1]
        size = ses_next(sizes, self.alpha)
        interval = ses_next(_inter_demand_intervals(y), self.alpha)
        return size / interval if interval != 0.0 else size


class ADIDA(_FlatForecaster):
    """Aggregate-disaggregate intermittent demand approach.

    The series is aggregated into blocks whose length is the (rounded) mean
    inter-demand interval, forecast with optimised SES, and the block forecast is
    spread evenly over its periods.
    """

    def _point(self, y):
        if (y == 0).all():
            return 0.0
        level = round(_inter_demand_intervals(y).mean())
        return _aggregated_ses(y, level)


class IMAPA(_FlatForecaster):
    """Intermittent multiple aggregation prediction algorithm.

    Averages the ADIDA-style per-period forecasts over every aggregation level from 1
    to the (rounded) mean inter-demand interval.
    """

    def _point(self, y):
        if (y == 0).all():
            return 0.0
        max_level = round(_inter_demand_intervals(y).mean().item())
        return np.mean([_aggregated_ses(y, k) for k in range(1, max_level + 1)])
