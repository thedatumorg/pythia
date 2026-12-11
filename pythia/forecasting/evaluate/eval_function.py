import numpy as np

# sklearn metrics
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import logging

from .metrics import (  # noqa: F401  (metric definitions live in metrics.py; re-exported here)
    area_under_tolerance_curve,
    directional_accuracy,
    dynamic_time_warping,
    geometric_mean_relative_absolute_error,
    mase_denominators,
    mean_absolute_ranged_relative_error,
    mean_asymmetric_error,
    mean_linex_error,
    mean_relative_absolute_error,
    mean_squared_percentage_error,
    overall_percentage_error,
    overall_weighted_average,
    pearson_correlation,
    theil_u2,
    mean_squared_log_error,
    mean_arctangent_absolute_percentage_error,
    mean_error,
    median_absolute_error,
    modified_symmetric_mean_absolute_percentage_error,
    multichannel_mean_absolute_scaled_error,
    multichannel_root_mean_squared_scaled_error,
    normalized_root_mean_squared_error,
    rmsse_denominators,
    temporal_distortion_index,
    symmetric_mean_absolute_percentage_error,
    weighted_absolute_percentage_error,
    weighted_quantile_loss,
)

logger = logging.getLogger(__name__)

# Point-forecast metrics computed by default. "mase" is added automatically when
# evaluate_model gets mase_scale or history. "wql" is not a default: for a point
# forecast it is the 0.5-quantile loss, identical to "wape" (still available via
# selected_metrics); the multi-quantile WQL is reported by evaluate_quantiles().
default_evaluation_metrics = [
    "mae",
    "mse",
    "rmse",
    "mape",
    "smape",
    "msmape",
    "wape",
    "r2",
    "rmsle",
]

# Further point-forecast metrics, computed only when listed in ``selected_metrics``
# ("rmsse" needs rmsse_scale or history). See docs/evaluation.rst for the definitions.
optional_evaluation_metrics = [
    "me", "medae", "nrmse", "maape", "rmsse", "wql",
    "mspe", "rmspe", "ope", "marre", "autc", "asym_error", "linex", "corr", "da",
    "dtw", "tdi",
]

# Point metrics relative to a benchmark forecast: need evaluate_model(..., benchmark=...)
# ("owa" also needs mase_scale or history).
benchmark_evaluation_metrics = ["mrae", "gmrae", "theil_u2", "owa"]

# Point metrics that take keyword arguments via evaluate_model(..., metric_kwargs={name: {...}}).
_METRIC_FUNCS = {
    "nrmse": normalized_root_mean_squared_error,
    "asym_error": mean_asymmetric_error,
    "linex": mean_linex_error,
    "autc": area_under_tolerance_curve,
}













def evaluate_model(
    true_val,
    prediction,
    selected_metrics=None,
    multioutput=None,
    classification_average="binary",
    mase_scale=None,
    history=None,
    seasonal_period=1,
    rmsse_scale=None,
    benchmark=None,
    metric_kwargs=None,
):
    """Point-forecast metrics.

    Parameters
    ----------
    true_val, prediction : array of shape (N, C) or (N, H, C)
        Ground truth and point forecasts.
    selected_metrics : list of str, optional
        Metric names; defaults to ``default_evaluation_metrics``.
    multioutput : str, optional
        Passed to the scikit-learn metrics (e.g. ``"raw_values"``).
    mase_scale : array of shape (C,), optional
        Per-channel MASE denominators.
    history : array or DataFrame, optional
        Past values used to derive the MASE denominators when ``mase_scale`` is not
        given (see :func:`metrics.mase_denominators`).
    seasonal_period : int, default=1
        Seasonal lag for the denominators derived from ``history``.
    rmsse_scale : array of shape (C,), optional
        Per-channel RMSSE denominators (see :func:`metrics.rmsse_denominators`); derived
        from ``history`` when not given and ``"rmsse"`` is requested.
    benchmark : array of the same shape as ``prediction``, optional
        Benchmark forecast (e.g. naive or seasonal naive) for the relative metrics
        ``benchmark_evaluation_metrics`` (``mrae``, ``gmrae``, ``theil_u2``, ``owa``).
    metric_kwargs : dict, optional
        Keyword arguments per metric, e.g. ``{"nrmse": {"normalization": "iqr"},
        "linex": {"a": -0.5}}``.

    Returns
    -------
    dict
        Metric name -> value. Metric definitions live in ``metrics.py``. Besides the
        defaults, ``optional_evaluation_metrics`` can be requested via ``selected_metrics``.
    """

    assert true_val.shape == prediction.shape
    metric_kwargs = metric_kwargs or {}
    raw_true, raw_pred = true_val, prediction  # directional accuracy needs the window structure
    if benchmark is not None:
        benchmark = np.asarray(benchmark)
        if benchmark.shape != true_val.shape:
            raise ValueError(f"benchmark shape {benchmark.shape} does not match {true_val.shape}.")

    # flatten if 3D
    if len(true_val.shape) == 3:
        if benchmark is not None:
            benchmark = benchmark.reshape(-1, true_val.shape[-1])
        true_val = true_val.reshape(-1, true_val.shape[-1])
        prediction = prediction.reshape(-1, true_val.shape[-1])

    if selected_metrics is None:
        selected_metrics = default_evaluation_metrics

    # MASE needs per-channel denominators: given directly, or derived from the history
    if mase_scale is None and history is not None:
        mase_scale = mase_denominators(history, seasonal_period)
    if mase_scale is not None and "mase" not in selected_metrics:
        selected_metrics = list(selected_metrics) + ["mase"]

    eval_metrics = {}

    def calculate_metric(metric_name):
        if metric_name == "mse":
            return (
                mean_squared_error(true_val, prediction)
                if multioutput is None
                else mean_squared_error(true_val, prediction, multioutput=multioutput)
            )
        elif metric_name == "rmse":
            mse = (
                mean_squared_error(true_val, prediction)
                if multioutput is None
                else mean_squared_error(true_val, prediction, multioutput=multioutput)
            )
            return np.sqrt(mse)
        elif metric_name == "mae":
            return (
                mean_absolute_error(true_val, prediction)
                if multioutput is None
                else mean_absolute_error(true_val, prediction, multioutput=multioutput)
            )
        elif metric_name == "r2":
            if len(true_val) < 2:
                logger.warning("Warning: R² score is not well-defined with less than two samples. Skipping R² calculation.")
                return None
            return (
                r2_score(true_val, prediction)
                if multioutput is None
                else r2_score(true_val, prediction, multioutput=multioutput)
            )
        elif metric_name == "mape":
            return (
                mean_absolute_percentage_error(true_val, prediction)
                if multioutput is None
                else mean_absolute_percentage_error(
                    true_val, prediction, multioutput=multioutput
                )
            )
        elif metric_name == "wql":
            return weighted_quantile_loss(true_val, prediction, quantile=0.5)
        elif metric_name == "rmsle":
            msle = mean_squared_log_error(true_val, prediction)
            return np.sqrt(msle)
        elif metric_name == "smape":
            return symmetric_mean_absolute_percentage_error(true_val, prediction)
        elif metric_name == "msmape":
            return modified_symmetric_mean_absolute_percentage_error(true_val, prediction)
        elif metric_name == "wape":
            return weighted_absolute_percentage_error(true_val, prediction)
        elif metric_name == "mase":
            if mase_scale is None:
                raise ValueError("MASE requires mase_scale (per-channel denominators).")
            mase, per_channel = multichannel_mean_absolute_scaled_error(
                true_val, prediction, mase_scale
            )
            return per_channel if multioutput == "raw_values" else mase
        elif metric_name == "me":
            return mean_error(true_val, prediction)
        elif metric_name == "medae":
            return median_absolute_error(true_val, prediction)
        elif metric_name in _METRIC_FUNCS:
            return _METRIC_FUNCS[metric_name](true_val, prediction, **metric_kwargs.get(metric_name, {}))
        elif metric_name == "maape":
            return mean_arctangent_absolute_percentage_error(true_val, prediction)
        elif metric_name == "rmsse":
            scale = rmsse_scale
            if scale is None:
                if history is None:
                    raise ValueError("RMSSE requires rmsse_scale or history.")
                scale = rmsse_denominators(history, seasonal_period)
            rmsse, per_channel = multichannel_root_mean_squared_scaled_error(true_val, prediction, scale)
            return per_channel if multioutput == "raw_values" else rmsse
        elif metric_name == "mspe":
            return mean_squared_percentage_error(true_val, prediction)
        elif metric_name == "rmspe":
            return mean_squared_percentage_error(true_val, prediction, root=True)
        elif metric_name == "ope":
            return overall_percentage_error(true_val, prediction)
        elif metric_name == "marre":
            return mean_absolute_ranged_relative_error(true_val, prediction)
        elif metric_name == "corr":
            return pearson_correlation(true_val, prediction)
        elif metric_name == "da":
            return directional_accuracy(raw_true, raw_pred)
        elif metric_name == "dtw":
            return dynamic_time_warping(raw_true, raw_pred)
        elif metric_name == "tdi":
            return temporal_distortion_index(raw_true, raw_pred)
        elif metric_name == "mrae":
            return mean_relative_absolute_error(true_val, prediction, benchmark)
        elif metric_name == "gmrae":
            return geometric_mean_relative_absolute_error(true_val, prediction, benchmark)
        elif metric_name == "theil_u2":
            return theil_u2(true_val, prediction, benchmark)
        elif metric_name == "owa":
            if mase_scale is None:
                raise ValueError("OWA requires mase_scale or history (for its MASE part).")
            return overall_weighted_average(true_val, prediction, benchmark, mase_scale)
        elif metric_name == "accuracy":
            return accuracy_score(true_val, prediction)
        elif metric_name == "precision":
            return precision_score(
                true_val, prediction, average=classification_average
            )
        elif metric_name == "recall":
            return recall_score(true_val, prediction, average=classification_average)
        elif metric_name == "f1":
            return f1_score(true_val, prediction, average=classification_average)
        else:
            raise ValueError(f"Unknown metric: {metric_name}")

    for metric in selected_metrics:
        eval_metrics[metric] = calculate_metric(metric)

    shown = [(m, v) for m, v in eval_metrics.items() if v is not None]
    if multioutput:
        for metric, value in shown:
            logger.info(f"{metric.upper()}: {value}")
    elif shown:
        logger.info(" ".join(f"{m.upper()}={v:.4f}" for m, v in shown))

    return eval_metrics


# ---------------------------------------------------------------------------
# probabilistic (quantile) forecast metrics -- metric definitions live in metrics.py
# ---------------------------------------------------------------------------
default_quantile_metrics = ["crps", "wql", "coverage", "interval_width", "nominal_coverage"]
# computed only when listed in selected_metrics ("msis" needs mase_scale or history)
optional_quantile_metrics = ["msis", "calibration_error", "interval_score", "incs", "interval_violation"]


def evaluate_quantiles(true_val, quantile_preds, quantiles, selected_metrics=None,
                       mase_scale=None, history=None, seasonal_period=1):
    """Quantile-forecast metrics (the probabilistic counterpart of :func:`evaluate_model`).

    Parameters
    ----------
    true_val : array of shape (..., C)
        Ground truth, e.g. (n_windows, pred_len, n_channels).
    quantile_preds : array of shape (..., C, Q)
        Quantile forecasts, last axis aligned with ``quantiles``.
    quantiles : sequence of float
        Quantile levels in (0, 1), increasing.
    selected_metrics : list of str, optional
        Defaults to ``default_quantile_metrics``. ``optional_quantile_metrics`` can be added:
        ``"msis"`` (mean scaled interval score of the outermost interval, M4; needs
        ``mase_scale`` or ``history``), ``"interval_score"`` (unscaled), ``"incs"`` (interval
        non-conformity score), ``"interval_violation"`` and ``"calibration_error"``.
    mase_scale, history, seasonal_period
        Seasonal-naive MAE denominators for MSIS, as in :func:`evaluate_model`.

    Returns
    -------
    dict
        ``crps`` (quantile-based CRPS, :func:`metrics.CRPS`), ``wql`` (mean weighted
        quantile loss, :func:`metrics.WQL`) and, with two or more levels, ``coverage``,
        ``interval_width`` and ``nominal_coverage`` of the interval between the lowest
        and highest level.
    """
    from . import metrics as M

    y = np.asarray(true_val, dtype=float)
    q = np.asarray(quantile_preds, dtype=float)
    if q.shape[:-1] != y.shape or q.shape[-1] != len(quantiles):
        raise ValueError(f"quantile_preds shape {q.shape} does not match true_val {y.shape} x {len(quantiles)} levels")
    wanted = default_quantile_metrics if selected_metrics is None else list(selected_metrics)
    unknown = set(wanted) - set(default_quantile_metrics) - set(optional_quantile_metrics)
    if unknown:
        raise ValueError(f"Unknown quantile metric(s): {sorted(unknown)}")
    out = {}
    if "crps" in wanted:
        out["crps"] = M.CRPS(q, y, quantiles)
    if "wql" in wanted:
        out["wql"] = M.WQL(q, y, quantiles)
    if "calibration_error" in wanted:
        out["calibration_error"] = M.CALIBRATION_ERROR(q, y, quantiles)
    if len(quantiles) >= 2:
        lo, hi = q[..., 0], q[..., -1]
        alpha = 1.0 - float(quantiles[-1] - quantiles[0])
        if "coverage" in wanted:
            out["coverage"] = M.COVERAGE(lo, hi, y)
        if "interval_width" in wanted:
            out["interval_width"] = M.INTERVAL_WIDTH(lo, hi)
        if "nominal_coverage" in wanted:
            out["nominal_coverage"] = float(quantiles[-1] - quantiles[0])
        if "msis" in wanted:
            if mase_scale is None:
                if history is None:
                    raise ValueError("MSIS requires mase_scale or history.")
                mase_scale = mase_denominators(history, seasonal_period)
            out["msis"] = M.MSIS(lo, hi, y, alpha, mase_scale)
        if "interval_score" in wanted:
            out["interval_score"] = M.INTERVAL_SCORE(lo, hi, y, alpha)
        if "incs" in wanted:
            out["incs"] = M.INTERVAL_NONCONFORMITY(lo, hi, y)
        if "interval_violation" in wanted:
            out["interval_violation"] = M.INTERVAL_VIOLATION(lo, hi, y)
    elif {"msis", "interval_score", "incs", "interval_violation"} & set(wanted):
        raise ValueError("Interval metrics (msis, interval_score, incs, interval_violation) "
                         "need at least two quantile levels.")
    logger.info("quantile " + " ".join(f"{k.upper()}={v:.4f}" for k, v in out.items()), extra={"tag": "metric"})
    return out
