import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2).sum(0) * ((pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe


# ---------------------------------------------------------------------------
# point forecast metrics used by evaluate_model
# ---------------------------------------------------------------------------
def weighted_quantile_loss(true_val, prediction, quantile=0.5):
    return 2 * np.mean(
            np.nansum(np.abs((true_val - prediction) * ((true_val <= prediction) - quantile)), axis=0)
            / np.nansum(np.abs(true_val))
        )


def symmetric_mean_absolute_percentage_error(true_val, prediction):
    return np.mean(2 * (np.abs(true_val - prediction) / (np.abs(true_val) + np.abs(prediction))))


def modified_symmetric_mean_absolute_percentage_error(true_val, prediction, epsilon=0.1):
    """
    Calculate the Modified Symmetric Mean Absolute Percentage Error (MSMAPE).
    The 100% multiplier is omitted to keep the output scale between 0 and 2,
    aligning with the standard SMAPE metric scale.
    
    Parameters:
        true_val (np.ndarray): Ground truth values.
        prediction (np.ndarray): Predicted values.
        epsilon (float): Small constant to prevent division by zero or explosion on tiny values.
        
    Returns:
        float: The computed MSMAPE value.
    """
    numerator = 2 * np.abs(prediction - true_val)
    denominator = np.maximum(np.abs(true_val) + np.abs(prediction) + epsilon, 0.5 + epsilon)
    
    return np.mean(numerator / denominator)


def mean_squared_log_error(true_val, prediction):
    y_true = np.clip(true_val, a_min=0.0, a_max=None)
    y_pred = np.clip(prediction, a_min=0.0, a_max=None)

    # mean squared log error; evaluate_model reports its square root as 'rmsle'
    # (this helper used to return the root already, so 'rmsle' was MSLE ** 0.25)
    return np.power(np.log1p(y_pred) - np.log1p(y_true), 2).mean()


def weighted_absolute_percentage_error(true_val, prediction):
    return np.abs((true_val - prediction)).sum() / np.abs(true_val).sum()


def multichannel_mean_absolute_scaled_error(true_val, prediction, mase_scale=None, history=None, seasonal_period=1):
    """
    MASE for multichannel forecasts with one fixed denominator per channel.

    Each channel's MAE is divided by its own denominator (in-sample seasonal-naive
    MAE computed outside), then averaged over channels. Channels with a zero
    denominator are skipped (no epsilon), matching result_recal/recalculate_mase.py.

    Parameters:
        true_val (np.ndarray): Ground truth values, shape (T, C).
        prediction (np.ndarray): Predicted values, shape (T, C).
        mase_scale (np.ndarray): Denominators, shape (C,), aligned to the channel axis.

    Returns:
        tuple: (mase, per_channel_mase). mase is None if every channel is skipped;
        per_channel_mase holds NaN for skipped channels.
    """
    if mase_scale is None:
        if history is None:
            raise ValueError("MASE needs either mase_scale (per-channel denominators) or history.")
        mase_scale = mase_denominators(history, seasonal_period)
    true_val = np.asarray(true_val, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    mase_scale = np.asarray(mase_scale, dtype=np.float64).reshape(-1)

    if true_val.ndim == 1:
        true_val = true_val.reshape(-1, 1)
        prediction = prediction.reshape(-1, 1)
    if mase_scale.shape[0] != true_val.shape[-1]:
        raise ValueError(
            f"mase_scale has {mase_scale.shape[0]} channels, "
            f"but inputs have {true_val.shape[-1]}."
        )
    if not np.isfinite(mase_scale).all() or (mase_scale < 0).any():
        raise ValueError(f"Invalid MASE denominators: {mase_scale}")

    channel_mae = np.abs(true_val - prediction).mean(axis=0)
    valid = mase_scale > 0
    per_channel = np.full(channel_mae.shape, np.nan)
    per_channel[valid] = channel_mae[valid] / mase_scale[valid]

    if not valid.any():
        return None, per_channel
    return float(per_channel[valid].mean()), per_channel

def mase_denominators(history, seasonal_period=1):
    """Per-channel MASE denominators: in-sample MAE of the seasonal-naive forecast.

    ``mean_t |y_t - y_{t-m}|`` over the history (m = ``seasonal_period``), after forward-
    and back-filling gaps. This is the single definition used by the benchmark
    pipeline (``calculate_mase_denominators``) and by ``evaluate_model(history=...)``.

    Parameters
    ----------
    history : array (T,) or (T, C), or DataFrame
        Past values. A DataFrame may be long (``date, cols, data``; one series) or wide
        (``date`` plus one column per channel, optional ``id``); channels are ordered by
        name, which matches the channel order of forecaster outputs.
    seasonal_period : int, default=1
        Seasonal lag m (1 = naive forecast).

    Returns
    -------
    pandas.Series (DataFrame input, indexed by channel) or numpy.ndarray of shape (C,).
    """
    import pandas as pd

    if seasonal_period < 1:
        raise ValueError("seasonal_period must be a positive integer.")
    if isinstance(history, pd.DataFrame):
        if {"cols", "data"} <= set(history.columns):
            wide = history.pivot(index="date", columns="cols", values="data")
        else:
            wide = history.drop(columns=[c for c in ("id",) if c in history.columns]).set_index("date")
            wide = wide[sorted(wide.columns)]
        as_series = True
    else:
        arr = np.asarray(history, dtype=float)
        wide = pd.DataFrame(arr.reshape(len(arr), -1))
        as_series = False
    wide = wide.sort_index().ffill().bfill()
    if len(wide) <= seasonal_period:
        raise ValueError(f"history length {len(wide)} must be greater than seasonal_period={seasonal_period}.")
    denominators = wide.diff(periods=seasonal_period).abs().iloc[seasonal_period:].mean(axis=0)
    denominators.name = "mase_denominator"
    return denominators if as_series else denominators.to_numpy()


def mean_error(true_val, prediction):
    """Mean error (bias), ``mean(prediction - true)``: positive = over-forecasting."""
    return float(np.mean(np.asarray(prediction, dtype=float) - np.asarray(true_val, dtype=float)))


def median_absolute_error(true_val, prediction):
    """Median absolute error, ``median(|true - prediction|)`` (robust to outliers)."""
    return float(np.median(np.abs(np.asarray(true_val, dtype=float) - np.asarray(prediction, dtype=float))))


def normalized_root_mean_squared_error(true_val, prediction, normalization="mean"):
    """RMSE divided by a scale of the ground truth (scale-free).

    ``normalization``: ``"mean"`` (mean absolute value, default; the coefficient of variation
    of the error), ``"sd"`` (standard deviation), ``"iqr"`` (interquartile range) or
    ``"range"`` (max - min).
    """
    y = np.asarray(true_val, dtype=float)
    if normalization == "mean":
        scale = np.mean(np.abs(y))
    elif normalization == "sd":
        scale = np.std(y)
    elif normalization == "iqr":
        q75, q25 = np.percentile(y, [75, 25])
        scale = q75 - q25
    elif normalization == "range":
        scale = np.max(y) - np.min(y)
    else:
        raise ValueError(f"Unknown normalization {normalization!r}; choose mean, sd, iqr or range.")
    if scale == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y - np.asarray(prediction, dtype=float)) ** 2)) / scale)


def mean_arctangent_absolute_percentage_error(true_val, prediction):
    """MAAPE, ``mean(arctan(|true - prediction| / |true|))`` in radians, bounded by pi/2.

    Kim & Kim (2016). Defined at ``true == 0``: 0 for an exact forecast, pi/2 otherwise.
    """
    y = np.asarray(true_val, dtype=float)
    err = np.abs(y - np.asarray(prediction, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = err / np.abs(y)
    ratio = np.where((err == 0), 0.0, ratio)  # 0/0 -> 0; x/0 -> inf -> arctan = pi/2
    return float(np.mean(np.arctan(ratio)))


def _as_2d(true_val, prediction):
    """Float copies reshaped to (n, C), channels on the last axis."""
    y = np.asarray(true_val, dtype=float)
    p = np.asarray(prediction, dtype=float)
    c = y.shape[-1] if y.ndim > 1 else 1
    return y.reshape(-1, c), p.reshape(-1, c)


def mean_squared_percentage_error(true_val, prediction, root=False):
    """MSPE, ``mean(((true - prediction) / true)^2)``; ``root=True`` gives RMSPE.

    Like MAPE, it is undefined at ``true == 0`` (the denominator is floored at machine epsilon).
    """
    y = np.asarray(true_val, dtype=float)
    ratio = (y - np.asarray(prediction, dtype=float)) / np.maximum(np.abs(y), np.finfo(float).eps)
    mspe = float(np.mean(ratio ** 2))
    return float(np.sqrt(mspe)) if root else mspe


def overall_percentage_error(true_val, prediction):
    """OPE, ``|sum(true - prediction)| / |sum(true)|``: aggregate bias relative to the total."""
    y = np.asarray(true_val, dtype=float)
    total = np.abs(np.sum(y))
    if total == 0:
        return float("nan")
    return float(np.abs(np.sum(y - np.asarray(prediction, dtype=float))) / total)


def _channel_ranges(y):
    rng = y.max(axis=0) - y.min(axis=0)
    return np.where(rng > 0, rng, np.nan)


def mean_absolute_ranged_relative_error(true_val, prediction):
    """MARRE, ``mean(|true - prediction| / (max(true) - min(true)))``, range per channel.

    Channels with a constant ground truth (zero range) are skipped.
    """
    y, p = _as_2d(true_val, prediction)
    per_channel = np.abs(y - p).mean(axis=0) / _channel_ranges(y)
    return float(np.nanmean(per_channel)) if np.isfinite(per_channel).any() else float("nan")


def area_under_tolerance_curve(true_val, prediction, n_tolerances=101):
    """AUTC: area under the curve of "share of points with ranged error <= tolerance".

    The ranged error is ``|true - prediction| / (max(true) - min(true))`` per channel; the
    curve is evaluated at ``n_tolerances`` tolerances evenly spaced in [0, 1] and its
    mean is returned (1 = perfect, higher is better).
    """
    y, p = _as_2d(true_val, prediction)
    rng = _channel_ranges(y)
    keep = np.isfinite(rng)
    if not keep.any():
        return float("nan")
    err = (np.abs(y - p)[:, keep] / rng[keep]).reshape(-1)
    tol = np.linspace(0.0, 1.0, n_tolerances)
    return float(np.mean((err[None, :] <= tol[:, None]).mean(axis=1)))


def mean_asymmetric_error(true_val, prediction, asymmetric_threshold=0.0,
                          left_error_function="squared", right_error_function="absolute",
                          left_error_penalty=1.0, right_error_penalty=1.0):
    """Mean asymmetric error (defaults as in sktime).

    With ``e = true - prediction``: errors ``e <= asymmetric_threshold`` (over-forecasts)
    get ``left_error_penalty * f_left(e)``, the others ``right_error_penalty * f_right(e)``,
    where each ``f`` is ``"squared"`` or ``"absolute"``.
    """
    funcs = {"squared": np.square, "absolute": np.abs}
    if left_error_function not in funcs or right_error_function not in funcs:
        raise ValueError("error functions must be 'squared' or 'absolute'.")
    e = np.asarray(true_val, dtype=float) - np.asarray(prediction, dtype=float)
    loss = np.where(e <= asymmetric_threshold,
                    left_error_penalty * funcs[left_error_function](e),
                    right_error_penalty * funcs[right_error_function](e))
    return float(np.mean(loss))


def mean_linex_error(true_val, prediction, a=1.0, b=1.0):
    """Mean LinEx loss, ``b * (exp(a*e) - a*e - 1)`` with ``e = true - prediction``.

    ``a > 0`` penalises under-forecasts exponentially, ``a < 0`` over-forecasts. Scale-dependent:
    on data with large values compute it on normalised series.
    """
    if a == 0 or b <= 0:
        raise ValueError("LinEx needs a != 0 and b > 0.")
    e = np.asarray(true_val, dtype=float) - np.asarray(prediction, dtype=float)
    return float(np.mean(b * (np.exp(a * e) - a * e - 1.0)))


def pearson_correlation(true_val, prediction):
    """Pearson correlation between forecast and ground truth per channel, averaged over channels.

    Channels where either series is constant are skipped.
    """
    y, p = _as_2d(true_val, prediction)
    yc, pc = y - y.mean(axis=0), p - p.mean(axis=0)
    denom = np.sqrt((yc ** 2).sum(axis=0) * (pc ** 2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (yc * pc).sum(axis=0) / denom
    corr = corr[denom > 0]
    return float(corr.mean()) if corr.size else float("nan")


def directional_accuracy(true_val, prediction):
    """Share of steps where the forecast moves in the same direction as the ground truth.

    Compares ``sign(true_t - true_{t-1})`` with ``sign(prediction_t - prediction_{t-1})``
    along the time axis: axis 1 for ``(n_windows, pred_len, C)`` inputs (within each
    window), axis 0 for ``(T, C)`` inputs.
    """
    y = np.asarray(true_val, dtype=float)
    p = np.asarray(prediction, dtype=float)
    axis = 1 if y.ndim == 3 else 0
    if y.shape[axis] < 2:
        return float("nan")
    return float(np.mean(np.sign(np.diff(y, axis=axis)) == np.sign(np.diff(p, axis=axis))))


def _windows(true_val, prediction):
    """Series to compare along time, shape (B, H): one per window and channel for
    ``(n_windows, pred_len, C)`` inputs, one per channel for ``(T, C)`` or ``(T,)`` inputs."""
    y = np.asarray(true_val, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if y.ndim == 1:
        y, p = y[:, None], p[:, None]
    if y.ndim == 2:
        y, p = y[None], p[None]
    # (N, H, C) -> (N * C, H)
    return y.transpose(0, 2, 1).reshape(-1, y.shape[1]), p.transpose(0, 2, 1).reshape(-1, p.shape[1])


def _dtw(y, p):
    """Batched DTW with squared local cost. y, p: (B, H). Returns (distance, tdi), each (B,).

    distance = sqrt(min over warping paths of sum (y_i - p_j)^2) (the tslearn convention);
    tdi = sum over the optimal path of (i - j)^2 / H^2 (the DILATE temporal distortion index).
    Cost is O(B * H^2) time and memory, so this is meant for forecast windows.
    """
    B, H = y.shape
    cost = (y[:, :, None] - p[:, None, :]) ** 2
    D = np.full((B, H + 1, H + 1), np.inf)
    D[:, 0, 0] = 0.0
    for s in range(2, 2 * H + 1):  # anti-diagonals i + j = s (1-based)
        i = np.arange(max(1, s - H), min(H, s - 1) + 1)
        j = s - i
        prev = np.minimum(np.minimum(D[:, i - 1, j - 1], D[:, i - 1, j]), D[:, i, j - 1])
        D[:, i, j] = cost[:, i - 1, j - 1] + prev
    # backtrack all optimal paths at once
    b = np.arange(B)
    i = np.full(B, H)
    j = np.full(B, H)
    shift = (i - j).astype(float) ** 2
    while True:
        active = (i > 1) | (j > 1)
        if not active.any():
            break
        cand = np.stack([D[b, i - 1, j - 1], D[b, i - 1, j], D[b, i, j - 1]])  # diag, up, left
        step = np.argmin(cand, axis=0)
        di = np.where(active & (step != 2), 1, 0)
        dj = np.where(active & (step != 1), 1, 0)
        i, j = i - di, j - dj
        shift += np.where(active, (i - j).astype(float) ** 2, 0.0)
    return np.sqrt(D[:, H, H]), shift / H ** 2


def dynamic_time_warping(true_val, prediction):
    """DTW distance between forecast and ground truth (shape error, tolerant to time shifts).

    ``sqrt`` of the minimal sum of squared differences over warping paths, computed per window
    and channel and averaged. 0 for a perfect forecast; never above ``sqrt(sum (y - y_hat)^2)``.
    """
    y, p = _windows(true_val, prediction)
    return float(np.mean(_dtw(y, p)[0]))


def temporal_distortion_index(true_val, prediction):
    """TDI (Le Guen & Thome, DILATE 2019): timing error of the forecast.

    ``sum over the optimal DTW path of (i - j)^2 / H^2`` per window and channel, averaged;
    0 when the optimal alignment is the identity (no time shift).
    """
    y, p = _windows(true_val, prediction)
    return float(np.mean(_dtw(y, p)[1]))


def _relative_errors(true_val, prediction, benchmark):
    y = np.asarray(true_val, dtype=float)
    if benchmark is None:
        raise ValueError("relative metrics need a benchmark forecast (benchmark=...).")
    b = np.asarray(benchmark, dtype=float)
    if b.shape != y.shape:
        raise ValueError(f"benchmark shape {b.shape} does not match true_val {y.shape}.")
    eps = np.finfo(float).eps
    return np.abs(y - np.asarray(prediction, dtype=float)), np.abs(y - b), eps


def mean_relative_absolute_error(true_val, prediction, benchmark):
    """MRAE, ``mean(|true - prediction| / |true - benchmark|)`` (benchmark error floored at eps)."""
    e, e_b, eps = _relative_errors(true_val, prediction, benchmark)
    return float(np.mean(e / np.maximum(e_b, eps)))


def geometric_mean_relative_absolute_error(true_val, prediction, benchmark):
    """GMRAE, geometric mean of ``|true - prediction| / |true - benchmark|`` (both floored at eps)."""
    e, e_b, eps = _relative_errors(true_val, prediction, benchmark)
    return float(np.exp(np.mean(np.log(np.maximum(e, eps) / np.maximum(e_b, eps)))))


def theil_u2(true_val, prediction, benchmark):
    """Theil's U2 as a relative loss: ``RMSE(prediction) / RMSE(benchmark)``.

    With the naive (no-change) forecast as benchmark this is Theil's U2; < 1 beats the benchmark.
    """
    e, e_b, _ = _relative_errors(true_val, prediction, benchmark)
    denom = np.sqrt(np.mean(e_b ** 2))
    return float(np.sqrt(np.mean(e ** 2)) / denom) if denom > 0 else float("nan")


def overall_weighted_average(true_val, prediction, benchmark, mase_scale):
    """OWA (M4 competition): ``(sMAPE / sMAPE_b + MASE / MASE_b) / 2`` against a benchmark
    forecast (Naive2 in M4); < 1 beats the benchmark. ``mase_scale`` as for MASE."""
    _relative_errors(true_val, prediction, benchmark)  # validates the benchmark
    y = np.asarray(true_val, dtype=float)
    smape_m = symmetric_mean_absolute_percentage_error(y, prediction)
    smape_b = symmetric_mean_absolute_percentage_error(y, benchmark)
    y2, p2 = _as_2d(y, prediction)
    _, b2 = _as_2d(y, benchmark)
    mase_m, _ = multichannel_mean_absolute_scaled_error(y2, p2, mase_scale)
    mase_b, _ = multichannel_mean_absolute_scaled_error(y2, b2, mase_scale)
    if not smape_b or not mase_b or mase_m is None:
        return float("nan")
    return float(0.5 * (smape_m / smape_b + mase_m / mase_b))


def rmsse_denominators(history, seasonal_period=1):
    """Per-channel RMSSE denominators: in-sample MSE of the seasonal-naive forecast.

    ``mean_t (y_t - y_{t-m})^2`` over the history, with the same preprocessing as
    :func:`mase_denominators` (M5 competition definition).
    """
    import pandas as pd

    if seasonal_period < 1:
        raise ValueError("seasonal_period must be a positive integer.")
    if isinstance(history, pd.DataFrame):
        if {"cols", "data"} <= set(history.columns):
            wide = history.pivot(index="date", columns="cols", values="data")
        else:
            wide = history.drop(columns=[c for c in ("id",) if c in history.columns]).set_index("date")
            wide = wide[sorted(wide.columns)]
        as_series = True
    else:
        arr = np.asarray(history, dtype=float)
        wide = pd.DataFrame(arr.reshape(len(arr), -1))
        as_series = False
    wide = wide.sort_index().ffill().bfill()
    if len(wide) <= seasonal_period:
        raise ValueError(f"history length {len(wide)} must be greater than seasonal_period={seasonal_period}.")
    denominators = (wide.diff(periods=seasonal_period).iloc[seasonal_period:] ** 2).mean(axis=0)
    denominators.name = "rmsse_denominator"
    return denominators if as_series else denominators.to_numpy()


def multichannel_root_mean_squared_scaled_error(true_val, prediction, rmsse_scale):
    """RMSSE averaged over channels: ``sqrt(MSE_c / rmsse_scale_c)``.

    Channels with a zero denominator are skipped, as for MASE.
    Returns ``(rmsse, per_channel)``; ``rmsse`` is None if every channel is skipped.
    """
    y = np.asarray(true_val, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    scale = np.asarray(rmsse_scale, dtype=np.float64).reshape(-1)
    n_channels = y.shape[-1] if y.ndim > 1 else 1
    y, p = y.reshape(-1, n_channels), p.reshape(-1, n_channels)
    if scale.shape[0] != y.shape[-1]:
        raise ValueError(f"rmsse_scale has {scale.shape[0]} channels, but inputs have {y.shape[-1]}.")
    mse = ((y - p) ** 2).mean(axis=0)
    valid = scale > 0
    per_channel = np.full(mse.shape, np.nan)
    per_channel[valid] = np.sqrt(mse[valid] / scale[valid])
    if not valid.any():
        return None, per_channel
    return float(per_channel[valid].mean()), per_channel


# ---------------------------------------------------------------------------
# probabilistic (quantile) forecast metrics
#   pred: quantile forecasts with the quantile levels on the last axis, shape (..., Q)
#   true: ground truth, shape (...)
# ---------------------------------------------------------------------------
def PINBALL(pred, true, level):
    """Mean pinball (quantile) loss of one quantile level."""
    diff = np.asarray(true, dtype=float) - np.asarray(pred, dtype=float)
    return float(np.nanmean(np.maximum(level * diff, (level - 1) * diff)))


def CRPS(pred, true, levels):
    """Quantile-based CRPS approximation: mean over levels of 2 x pinball loss (data units).

    With a finite set of levels the tails are omitted, so this approximates (and for
    well-calibrated forecasts slightly over-estimates) the exact CRPS; it is the
    approximation used by GluonTS / GIFT-Eval / fev.
    """
    return float(np.mean([2 * PINBALL(pred[..., k], true, a) for k, a in enumerate(levels)]))


def WQL(pred, true, levels):
    """Mean weighted quantile loss: mean over levels of sum(2 x pinball) / sum(|y|) (GluonTS mean_wQuantileLoss)."""
    y = np.asarray(true, dtype=float)
    scale = np.nansum(np.abs(y))
    if scale <= 0:
        return float("nan")
    n = np.isfinite(y).sum()
    return float(np.mean([2 * PINBALL(pred[..., k], y, a) * n for k, a in enumerate(levels)]) / scale)


def COVERAGE(lower, upper, true):
    """Share of observations inside [lower, upper]."""
    y = np.asarray(true, dtype=float)
    return float(np.nanmean((y >= lower) & (y <= upper)))


def INTERVAL_WIDTH(lower, upper):
    """Mean width of the interval [lower, upper]."""
    return float(np.nanmean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def INTERVAL_SCORE(lower, upper, true, alpha):
    """Mean (Winkler) interval score of ``[lower, upper]``, in data units (unscaled MSIS)."""
    y = np.asarray(true, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    score = (hi - lo) + 2.0 / alpha * (lo - y) * (y < lo) + 2.0 / alpha * (y - hi) * (y > hi)
    return float(np.nanmean(score))


def INTERVAL_NONCONFORMITY(lower, upper, true):
    """Mean interval non-conformity score, ``max(lower - y, y - upper)`` (negative inside the
    interval); the score used by conformalized quantile regression."""
    y = np.asarray(true, dtype=float)
    return float(np.nanmean(np.maximum(np.asarray(lower, dtype=float) - y, y - np.asarray(upper, dtype=float))))


def INTERVAL_VIOLATION(lower, upper, true):
    """Mean distance of the observations outside ``[lower, upper]`` (0 inside)."""
    y = np.asarray(true, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    return float(np.nanmean(np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0)))


def CALIBRATION_ERROR(pred, true, levels):
    """Quantile calibration error: mean over levels of ``|share(y <= q_a) - a|``.

    The area between the empirical calibration curve and the diagonal (0 = perfectly calibrated).
    """
    y = np.asarray(true, dtype=float)
    ok = np.isfinite(y)
    return float(np.mean([abs(np.mean(y[ok] <= pred[..., k][ok]) - a) for k, a in enumerate(levels)]))


def MSIS(lower, upper, true, alpha, scale):
    """Mean scaled interval score (M4 competition) of the interval ``[lower, upper]``.

    ``IS = (upper - lower) + 2/alpha * (lower - y) * 1[y < lower] + 2/alpha * (y - upper) * 1[y > upper]``,
    averaged per channel and divided by that channel's seasonal-naive MAE (``scale``,
    e.g. :func:`mase_denominators`); channels with a zero scale are skipped.
    ``alpha`` is the nominal miscoverage, e.g. 0.2 for a 10%-90% interval.
    Arrays have the channel on the last axis.
    """
    y = np.asarray(true, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    score = (hi - lo) + 2.0 / alpha * (lo - y) * (y < lo) + 2.0 / alpha * (y - hi) * (y > hi)
    per_channel = score.reshape(-1, y.shape[-1]).mean(axis=0)
    scale = np.asarray(scale, dtype=float).reshape(-1)
    valid = scale > 0
    if not valid.any():
        return float("nan")
    return float(np.mean(per_channel[valid] / scale[valid]))
