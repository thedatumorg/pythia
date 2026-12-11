"""Unit tests for data-format helpers and evaluation metrics."""
import numpy as np
import pandas as pd
import pytest

from pythia.forecasting import detect_format, evaluate_model, long_to_wide, wide_to_long
from pythia.forecasting.evaluate.eval_function import (
    mean_squared_log_error,
    multichannel_mean_absolute_scaled_error,
)


# ---------------------------------------------------------------------------
# long <-> wide
# ---------------------------------------------------------------------------
@pytest.fixture
def long_df():
    dates = pd.date_range("2021-01-01", periods=4, freq="D")
    rows = [{"id": i, "date": d, "cols": c, "data": float(k)}
            for k, (i, d, c) in enumerate((i, d, c) for i in ["A", "B"] for d in dates for c in ["x", "y"])]
    return pd.DataFrame(rows)


def test_detect_format(long_df):
    assert detect_format(long_df) == "long"
    assert detect_format(long_to_wide(long_df)) == "wide"
    with pytest.raises(ValueError):
        detect_format(long_df[["id", "date"]])


def test_long_wide_roundtrip(long_df):
    wide = long_to_wide(long_df)
    assert list(wide.columns) == ["id", "date", "x", "y"]
    assert len(wide) == 8  # 2 ids x 4 dates
    back = wide_to_long(wide)
    pd.testing.assert_frame_equal(
        back.sort_values(["id", "date", "cols"]).reset_index(drop=True),
        long_df.sort_values(["id", "date", "cols"]).reset_index(drop=True),
        check_dtype=False,
    )


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
Y = np.array([[1.0], [2.0], [3.0]])
P = np.array([[2.0], [2.0], [5.0]])


def test_perfect_forecast_scores_zero():
    m = evaluate_model(Y, Y.copy())
    for k in ("mae", "mse", "rmse", "mape", "smape", "wape", "msmape", "rmsle"):
        assert m[k] == pytest.approx(0.0, abs=1e-12), k
    assert m["r2"] == pytest.approx(1.0)


def test_metric_values_against_hand_computation():
    m = evaluate_model(Y, P)
    assert m["mae"] == pytest.approx(1.0)                       # (1 + 0 + 2) / 3
    assert m["mse"] == pytest.approx(5 / 3)                     # (1 + 0 + 4) / 3
    assert m["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert m["wape"] == pytest.approx(3 / 6)                    # sum|e| / sum|y|
    assert m["mape"] == pytest.approx((1 / 1 + 0 + 2 / 3) / 3)
    assert m["smape"] == pytest.approx((2 * 1 / 3 + 0 + 2 * 2 / 8) / 3)


def test_mean_squared_log_error_helper_returns_msle():
    expected = np.mean((np.log1p(P) - np.log1p(Y)) ** 2)
    assert mean_squared_log_error(Y, P) == pytest.approx(expected)


def test_evaluate_model_rmsle_is_root_mean_squared_log_error():
    expected = np.sqrt(np.mean((np.log1p(P) - np.log1p(Y)) ** 2))
    assert evaluate_model(Y, P)["rmsle"] == pytest.approx(expected)


def test_mase_per_channel_scaling():
    y = np.array([[1.0, 10.0], [2.0, 20.0]])
    p = np.array([[2.0, 10.0], [2.0, 30.0]])
    mase, per_channel = multichannel_mean_absolute_scaled_error(y, p, mase_scale=[0.5, 5.0])
    np.testing.assert_allclose(per_channel, [0.5 / 0.5, 5.0 / 5.0])  # channel MAE / its denominator
    assert mase == pytest.approx(1.0)


def test_mase_skips_zero_denominator_channels():
    y = np.array([[1.0, 1.0], [2.0, 1.0]])
    mase, per_channel = multichannel_mean_absolute_scaled_error(y, y + 1, mase_scale=[1.0, 0.0])
    assert mase == pytest.approx(1.0)
    assert np.isnan(per_channel[1])


def test_evaluate_model_rejects_shape_mismatch():
    with pytest.raises(AssertionError):
        evaluate_model(Y, P[:2])


# ---------------------------------------------------------------------------
# quantile metrics
# ---------------------------------------------------------------------------
from pythia.forecasting.evaluate.eval_function import evaluate_quantiles  # noqa: E402


def test_quantile_metrics_perfect_forecast_is_zero():
    y = np.array([[1.0], [2.0], [3.0]])
    m = evaluate_quantiles(y, np.repeat(y[..., None], 3, axis=-1), [0.1, 0.5, 0.9])
    assert m["crps"] == pytest.approx(0.0) and m["wql"] == pytest.approx(0.0)
    assert m["coverage"] == pytest.approx(1.0) and m["interval_width"] == pytest.approx(0.0)


def test_quantile_metrics_calibrated_normal():
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    y = rng.normal(size=(20000, 1))
    levels = [0.1, 0.5, 0.9]
    q = np.stack([np.full_like(y, norm.ppf(a)) for a in levels], axis=-1)
    m = evaluate_quantiles(y, q, levels)
    assert m["coverage"] == pytest.approx(0.8, abs=0.01)
    # E[pinball_a] = pdf(ppf(a)) for a calibrated standard normal
    expected = np.mean([2 * norm.pdf(norm.ppf(a)) for a in levels])
    assert m["crps"] == pytest.approx(expected, rel=0.03)


def test_quantile_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError):
        evaluate_quantiles(np.zeros((4, 1)), np.zeros((4, 1, 2)), [0.1, 0.5, 0.9])


# ---------------------------------------------------------------------------
# MASE from history
# ---------------------------------------------------------------------------
from pythia.forecasting.evaluate.metrics import mase_denominators  # noqa: E402


@pytest.mark.parametrize("period", [1, 12])
def test_mase_from_history_equals_explicit_scale(period):
    rng = np.random.default_rng(0)
    hist = rng.normal(size=(60, 2)).cumsum(0)
    y = rng.normal(size=(5, 6, 2))
    p = y + rng.normal(scale=0.3, size=y.shape)
    dates = pd.date_range("2020", periods=60, freq="D")
    long_hist = pd.DataFrame([{"id": "A", "date": d, "cols": c, "data": hist[i, j]}
                              for i, d in enumerate(dates) for j, c in enumerate(["a", "b"])])
    wide_hist = pd.DataFrame({"id": "A", "date": dates, "a": hist[:, 0], "b": hist[:, 1]})
    expected = evaluate_model(y, p, mase_scale=mase_denominators(hist, period))["mase"]
    for h in (hist, long_hist, wide_hist):
        assert evaluate_model(y, p, history=h, seasonal_period=period)["mase"] == pytest.approx(expected, rel=0, abs=0)


def test_mase_denominator_is_seasonal_naive_mae():
    h = np.array([1.0, 3.0, 2.0, 6.0])
    assert mase_denominators(h, 1)[0] == pytest.approx((2 + 1 + 4) / 3)
    assert mase_denominators(h, 2)[0] == pytest.approx((1 + 3) / 2)


def test_point_defaults_drop_duplicate_wql():
    from pythia.forecasting.evaluate.eval_function import default_evaluation_metrics
    assert "wql" not in default_evaluation_metrics and "wape" in default_evaluation_metrics


# --- optional point metrics (ME, MedAE, NRMSE, MAAPE, RMSSE) and MSIS --------------------

def test_optional_point_metrics_match_definitions():
    rng = np.random.default_rng(1)
    hist = rng.normal(10, 2, (100, 2))
    y = rng.normal(10, 2, (4, 6, 2))
    p = y + rng.normal(0.3, 1, y.shape)
    out = evaluate_model(y, p, selected_metrics=["me", "medae", "nrmse", "maape", "rmsse"],
                         history=hist, seasonal_period=1)
    fy, fp = y.reshape(-1, 2), p.reshape(-1, 2)
    assert np.isclose(out["me"], np.mean(fp - fy))
    assert np.isclose(out["medae"], np.median(np.abs(fy - fp)))
    assert np.isclose(out["nrmse"], np.sqrt(np.mean((fy - fp) ** 2)) / np.mean(np.abs(fy)))
    assert np.isclose(out["maape"], np.mean(np.arctan(np.abs(fy - fp) / np.abs(fy))))
    denom = (np.diff(hist, axis=0) ** 2).mean(axis=0)
    expected = np.mean(np.sqrt(((fy - fp) ** 2).mean(axis=0) / denom))
    assert np.isclose(out["rmsse"], expected)


def test_maape_defined_at_zero():
    from pythia.forecasting.evaluate.metrics import mean_arctangent_absolute_percentage_error as maape
    assert maape(np.array([0.0, 0.0]), np.array([0.0, 0.0])) == 0.0
    assert np.isclose(maape(np.array([0.0]), np.array([1.0])), np.pi / 2)


def test_optional_metrics_not_in_defaults():
    y = np.ones((5, 1)) * 3.0
    out = evaluate_model(y, y + 0.1)
    assert not {"me", "medae", "nrmse", "maape", "rmsse"} & set(out)


def test_msis_matches_definition_and_is_opt_in():
    from pythia.forecasting.evaluate.eval_function import evaluate_quantiles
    rng = np.random.default_rng(2)
    hist = rng.normal(0, 1, (50, 1))
    y = rng.normal(0, 1, (3, 4, 1))
    q = np.stack([y - 1.0, y, y + 0.5], -1)
    q[0, 0, 0] = [y[0, 0, 0] + 0.2, y[0, 0, 0] + 0.3, y[0, 0, 0] + 0.4]  # one observation below the interval
    levels = [0.1, 0.5, 0.9]
    assert "msis" not in evaluate_quantiles(y, q, levels)
    out = evaluate_quantiles(y, q, levels, selected_metrics=["msis"], history=hist)
    lo, hi, a = q[..., 0], q[..., -1], 0.2
    score = (hi - lo) + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi)
    assert np.isclose(out["msis"], score.mean() / np.abs(np.diff(hist[:, 0])).mean())


# --- further optional metrics (families also offered by darts / sktime) ------------------

def _yp(seed=3):
    rng = np.random.default_rng(seed)
    y = rng.normal(10, 2, (4, 6, 2))
    return y, y + rng.normal(0.2, 1, y.shape)


def test_extra_point_metrics_match_definitions():
    y, p = _yp()
    names = ["mspe", "rmspe", "ope", "marre", "autc", "asym_error", "linex", "corr", "da"]
    out = evaluate_model(y, p, selected_metrics=names)
    fy, fp = y.reshape(-1, 2), p.reshape(-1, 2)
    e = fy - fp
    assert np.isclose(out["mspe"], np.mean((e / fy) ** 2))
    assert np.isclose(out["rmspe"], np.sqrt(out["mspe"]))
    assert np.isclose(out["ope"], abs(e.sum()) / abs(fy.sum()))
    rng = fy.max(0) - fy.min(0)
    assert np.isclose(out["marre"], np.mean(np.abs(e).mean(0) / rng))
    ranged = (np.abs(e) / rng).ravel()
    assert np.isclose(out["autc"], np.mean([(ranged <= t).mean() for t in np.linspace(0, 1, 101)]))
    assert np.isclose(out["asym_error"], np.mean(np.where(e <= 0, e ** 2, np.abs(e))))
    assert np.isclose(out["linex"], np.mean(np.exp(e) - e - 1))
    assert np.isclose(out["corr"], np.mean([np.corrcoef(fy[:, c], fp[:, c])[0, 1] for c in range(2)]))
    # directional accuracy is computed within each window (axis 1), not across window boundaries
    assert np.isclose(out["da"], np.mean(np.sign(np.diff(y, axis=1)) == np.sign(np.diff(p, axis=1))))


def test_extra_point_metrics_perfect_forecast():
    y, _ = _yp()
    out = evaluate_model(y, y.copy(), selected_metrics=["mspe", "ope", "marre", "autc", "linex", "corr", "da"])
    assert out["mspe"] == out["ope"] == out["marre"] == out["linex"] == 0.0
    assert out["autc"] == pytest.approx(1.0) and out["corr"] == pytest.approx(1.0) and out["da"] == 1.0


def test_metric_kwargs_and_nrmse_normalizations():
    y, p = _yp()
    fy, fp = y.reshape(-1, 2), p.reshape(-1, 2)
    rmse = np.sqrt(np.mean((fy - fp) ** 2))
    q75, q25 = np.percentile(fy, [75, 25])
    for norm, scale in [("sd", fy.std()), ("iqr", q75 - q25), ("range", fy.max() - fy.min())]:
        out = evaluate_model(y, p, selected_metrics=["nrmse"], metric_kwargs={"nrmse": {"normalization": norm}})
        assert np.isclose(out["nrmse"], rmse / scale), norm
    e = fy - fp
    out = evaluate_model(y, p, selected_metrics=["linex"], metric_kwargs={"linex": {"a": -0.5, "b": 2.0}})
    assert np.isclose(out["linex"], np.mean(2.0 * (np.exp(-0.5 * e) + 0.5 * e - 1)))


def test_benchmark_relative_metrics():
    y, p = _yp()
    bench = np.concatenate([y[:, :1], y[:, :-1]], axis=1)  # a no-change forecast within each window
    hist = np.random.default_rng(0).normal(10, 2, (50, 2))
    out = evaluate_model(y, p, selected_metrics=["mrae", "gmrae", "theil_u2", "owa"],
                         benchmark=bench, history=hist)
    fy, fp, fb = (a.reshape(-1, 2) for a in (y, p, bench))
    ea, eb = np.abs(fy - fp), np.maximum(np.abs(fy - fb), np.finfo(float).eps)
    assert np.isclose(out["mrae"], np.mean(ea / eb))
    assert np.isclose(out["gmrae"], np.exp(np.mean(np.log(ea / eb))))
    assert np.isclose(out["theil_u2"], np.sqrt(np.mean(ea ** 2) / np.mean((fy - fb) ** 2)))
    m_model = evaluate_model(y, p, selected_metrics=["smape"], history=hist)
    m_bench = evaluate_model(y, bench, selected_metrics=["smape"], history=hist)
    expected = 0.5 * (m_model["smape"] / m_bench["smape"] + m_model["mase"] / m_bench["mase"])
    assert np.isclose(out["owa"], expected)
    # the benchmark against itself scores 1
    same = evaluate_model(y, bench, selected_metrics=["theil_u2", "owa"], benchmark=bench, history=hist)
    assert same["theil_u2"] == pytest.approx(1.0) and same["owa"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        evaluate_model(y, p, selected_metrics=["mrae"])


def test_extra_quantile_metrics():
    y = np.array([[1.0], [2.0], [3.0], [4.0]])
    lo, mid, hi = y[:, 0] - 1.0, y[:, 0], y[:, 0] + 1.0
    lo[0], hi[0] = 2.0, 3.0  # first observation (1.0) is 1 below its interval
    q = np.stack([lo, mid, hi], -1)[:, None, :]
    levels = [0.1, 0.5, 0.9]
    out = evaluate_quantiles(y, q, levels,
                             selected_metrics=["calibration_error", "interval_score", "incs", "interval_violation"])
    assert np.isclose(out["interval_violation"], 1.0 / 4)
    assert np.isclose(out["incs"], (1.0 - 1.0 - 1.0 - 1.0) / 4)       # max(lo - y, y - hi)
    alpha = 0.2
    assert np.isclose(out["interval_score"], (1 + 2 / alpha * 1 + 2 + 2 + 2) / 4)
    share = [np.mean(y[:, 0] <= q[:, 0, k]) for k in range(3)]
    assert np.isclose(out["calibration_error"], np.mean(np.abs(np.array(share) - levels)))
    assert not set(out) & {"crps", "coverage"}
    assert not {"calibration_error", "incs"} & set(evaluate_quantiles(y, q, levels))


def _dtw_reference(a, b):
    n = len(a)
    D = np.full((n + 1, n + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return np.sqrt(D[n, n])


def test_dtw_and_tdi():
    y, p = _yp()
    out = evaluate_model(y, p, selected_metrics=["dtw", "tdi", "rmse"])
    ref = np.mean([_dtw_reference(y[w, :, c], p[w, :, c]) for w in range(y.shape[0]) for c in range(2)])
    assert np.isclose(out["dtw"], ref)
    # never above the (diagonal-path) Euclidean distance
    assert out["dtw"] <= np.mean(np.sqrt(((y - p) ** 2).sum(axis=1))) + 1e-12
    perfect = evaluate_model(y, y.copy(), selected_metrics=["dtw", "tdi"])
    assert perfect["dtw"] == 0.0 and perfect["tdi"] == 0.0
    # a forecast that is the truth delayed by one step: small shape error, positive timing error
    t = np.sin(np.linspace(0, 6, 40))[:, None]
    late = np.concatenate([t[:1], t[:-1]])
    m = evaluate_model(t, late, selected_metrics=["dtw", "tdi", "rmse"])
    assert m["tdi"] > 0 and m["dtw"] < np.sqrt(40) * m["rmse"]
