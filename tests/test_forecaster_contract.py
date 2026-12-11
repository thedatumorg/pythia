"""API contract tests, run for every registered forecaster (in the spirit of sktime's check_estimator).

Each check is parametrised over the registry, so a new model is covered automatically.
Which checks apply is driven by the model's tags (e.g. univariate-only models are not
given multivariate data). Known, documented failures live in ``known_failures.py``.
"""
import numpy as np
import pandas as pd
import pytest

import pythia.forecasting as pf
from conftest import H, MTS_LEVELS, build, fitted
from known_failures import KNOWN_FAILURES

FAMILIES = {"statistical", "machine_learning", "deep_learning", "foundation_model"}


def _params(check):
    out = []
    for name in sorted(pf.REGISTRY):
        cls = pf.REGISTRY[name]
        marks = []
        if cls.get_class_tag("family") == "foundation_model":
            marks.append(pytest.mark.fm)
        from conftest import SLOW_MODELS
        if name in SLOW_MODELS:
            marks.append(pytest.mark.slow)
        from conftest import missing_dependencies
        missing = missing_dependencies(name)
        if missing:
            marks.append(pytest.mark.skip(reason=f"missing optional dependencies: {missing}"))
        elif pf.missing_model_code(name):
            marks.append(pytest.mark.skip(reason="network code not distributed with pythia"))
        reason = KNOWN_FAILURES.get((name, check)) or KNOWN_FAILURES.get((name, "*"))
        if reason:
            marks.append(pytest.mark.xfail(reason=reason, strict=True))
        out.append(pytest.param(name, marks=marks, id=name))
    return out


def _require_ok(res):
    if res.error is not None:
        raise res.error


# ---------------------------------------------------------------------------
# metadata & parameters (no fitting)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", _params("tags"))
def test_tags_are_well_formed(name):
    tags = pf.REGISTRY[name].get_class_tags()
    assert tags["family"] in FAMILIES
    for k in ("capability:univariate", "capability:multivariate", "capability:probabilistic",
              "capability:exogenous", "pretrained", "requires_torch"):
        assert isinstance(tags[k], bool), k
    assert tags["capability:univariate"] or tags["capability:multivariate"]
    deps = tags["python_dependencies"]
    assert isinstance(deps, list) and all(isinstance(d, str) for d in deps)
    if tags["family"] in ("deep_learning", "foundation_model"):
        assert tags["requires_torch"] and "torch" in deps


@pytest.mark.parametrize("name", _params("params"))
def test_get_params_and_clone(name):
    model = build(name, num_features=1)
    params = model.get_params()
    assert {"model_config", "dataset_config"} <= set(params)
    clone = model.clone()
    assert type(clone) is type(model)
    assert clone.get_params() == params
    assert not clone.is_fitted


@pytest.mark.parametrize("name", _params("not_fitted"))
def test_predict_before_fit_raises(name):
    model = build(name, num_features=1)
    from conftest import make_uts
    with pytest.raises(pf.NotFittedError):
        model.predict(context_df=make_uts())
    with pytest.raises(pf.NotFittedError):
        model.rolling_predict(make_uts())


@pytest.mark.parametrize("name", _params("bad_input"))
def test_fit_rejects_non_dataframe(name):
    model = build(name, num_features=1)
    with pytest.raises(TypeError):
        model.fit(np.zeros((10, 3)))


# ---------------------------------------------------------------------------
# univariate behaviour
# ---------------------------------------------------------------------------
def _uts_params(check):
    return [p for p in _params(check) if pf.REGISTRY[p.values[0]].get_class_tag("capability:univariate")]


@pytest.mark.parametrize("name", _uts_params("uts_predict"))
def test_uts_fit_predict_output(name, fit_root):
    res = fitted(name, "uts", fit_root)
    _require_ok(res)
    out = res.predict_df
    assert isinstance(out, pd.DataFrame)
    assert len(out) == H
    assert {"id", "date", "y"} <= set(out.columns)
    expected_dates = pd.date_range("2020-01-01", periods=160, freq="D")[-H:]
    assert list(pd.to_datetime(out["date"])) == list(expected_dates)
    y = out["y"].to_numpy(dtype=float)
    assert np.isfinite(y).all()
    assert res.model.is_fitted


@pytest.mark.parametrize("name", _uts_params("uts_scale"))
def test_uts_forecast_is_on_the_data_scale(name, fit_root):
    """Forecasts must be in the units of the input (catches missing or double (de)normalisation)."""
    from conftest import make_uts
    res = fitted(name, "uts", fit_root)
    _require_ok(res)
    data = make_uts()["data"].to_numpy()
    lo, hi = data.min(), data.max()
    span = hi - lo
    y = res.predict_df["y"].to_numpy(dtype=float)
    assert ((y > lo - span) & (y < hi + span)).all(), (
        f"forecast range [{y.min():.2f}, {y.max():.2f}] is far outside the data range [{lo:.2f}, {hi:.2f}]")


@pytest.mark.parametrize("name", _uts_params("uts_consistency"))
def test_uts_predict_equals_last_rolling_window(name, fit_root):
    """predict(df[:-H]) and the last rolling_predict(df) window use the same context."""
    res = fitted(name, "uts", fit_root)
    _require_ok(res)
    # torch models: one window vs a batch of windows changes GPU reduction order slightly
    torch_model = pf.REGISTRY[name].get_class_tag("requires_torch")
    rtol, atol = (1e-3, 1e-4) if torch_model else (1e-5, 1e-6)
    np.testing.assert_allclose(res.predict_arr.reshape(-1), res.rolling_last.reshape(-1), rtol=rtol, atol=atol)


@pytest.mark.parametrize("name", _uts_params("no_side_effects"))
def test_does_not_write_to_cwd(name, fit_root):
    res = fitted(name, "uts", fit_root)
    _require_ok(res)
    assert res.files_written == [], f"wrote into the working directory: {res.files_written[:5]}"


# ---------------------------------------------------------------------------
# multivariate behaviour
# ---------------------------------------------------------------------------
def _mts_params(check, supported):
    return [p for p in _params(check)
            if bool(pf.REGISTRY[p.values[0]].get_class_tag("capability:multivariate")) is supported]


@pytest.mark.parametrize("name", _mts_params("mts_channels", supported=True))
def test_mts_channels_are_not_mixed_up(name, fit_root):
    """Channels appear as z, a, m (not alphabetical) with levels ~1000, ~0, ~50."""
    res = fitted(name, "mts", fit_root)
    _require_ok(res)
    out = res.predict_df
    assert len(out) == H
    means = {c: float(out[c].mean()) for c in MTS_LEVELS}
    # each channel's forecast must sit at that channel's own level (and scale)
    for c, level in MTS_LEVELS.items():
        tol = max(15.0, 0.1 * abs(level))
        assert abs(means[c] - level) < tol, (
            f"channel {c!r}: forecast mean {means[c]:.1f}, expected about {level:.0f} (all means: "
            + ", ".join(f"{k}={v:.1f}" for k, v in means.items()) + ")")


@pytest.mark.parametrize("name", _mts_params("mts_rejected", supported=False))
def test_univariate_only_model_rejects_mts(name):
    with pytest.raises(ValueError):
        build(name, num_features=3)


# ---------------------------------------------------------------------------
# quantile forecasts (capability:probabilistic)
# ---------------------------------------------------------------------------
QUANTILES = [0.1, 0.5, 0.9]


def _prob_params():
    return [p for p in _params("quantiles") if pf.REGISTRY[p.values[0]].get_class_tag("capability:probabilistic")]


@pytest.mark.parametrize("name", [p.values[0] for p in _params("quantiles_rejected")
                                  if not pf.REGISTRY[p.values[0]].get_class_tag("capability:probabilistic")][:5])
def test_non_probabilistic_model_rejects_quantiles(name):
    with pytest.raises(ValueError, match="does not support quantile"):
        pf.create_forecaster(name, pred_len=H, model_config={"model": name}, quantiles=QUANTILES)


@pytest.mark.parametrize("name", _prob_params())
def test_quantile_forecasts(name, fit_root):
    """quantiles=[...]: point forecast unchanged, extra quantile output with the right shape, monotone."""
    from conftest import make_mts, make_uts, seed_everything
    uts = pf.REGISTRY[name].get_class_tag("capability:univariate")
    df = make_uts() if uts else make_mts()  # multivariate-only models (VAR) get several channels
    train = df[df["date"] < df["date"].drop_duplicates().iloc[-H]]
    params = build(name, num_features=1 if uts else len(MTS_LEVELS)).get_params()  # before seeding: building consumes random numbers
    if pf.REGISTRY[name].get_class_tag("family") == "deep_learning":
        params["device"] = "cpu"  # GPU kernels are not bit-reproducible; this checks the head, not the GPU
    outs = []
    for q in (None, QUANTILES):
        seed_everything()
        m = pf.create_forecaster(name, **{**params, "quantiles": q})
        seed_everything()
        m.fit(data_df=train)
        outs.append(m.rolling_predict(df, return_type="array"))
    (p0, t0), (p, t, qp) = outs
    np.testing.assert_allclose(p, p0, rtol=1e-5, atol=1e-6)
    assert qp.shape == p.shape + (len(QUANTILES),)
    assert (np.diff(qp, axis=-1) >= -1e-4).all(), "quantiles must be non-decreasing"
    wide = m.predict(context_df=train)
    channels = ["y"] if uts else list(MTS_LEVELS)
    assert {f"{c}_q{q:g}" for c in channels for q in QUANTILES} <= set(wide.columns)


@pytest.mark.parametrize("name", [p for p in _params("default_seq_len")
                                  if pf.REGISTRY[p.values[0]].get_class_tag("family") == "machine_learning"])
def test_ml_model_fits_without_seq_len(name):
    """seq_len omitted: the ML forecasters fall back to the default look-back window."""
    from conftest import make_uts
    from pythia.forecasting.forecaster.machinelearning.sklearn_base import DEFAULT_SEQ_LEN
    df = make_uts()
    train = df[df["date"] < df["date"].drop_duplicates().iloc[-H]]
    m = pf.create_forecaster(name, pred_len=H, dataset_config={"frequency": "D"}, verbose=False)
    assert m.seq_len is None
    m.fit(train)
    assert m.seq_len == DEFAULT_SEQ_LEN
    assert len(m.predict(train)) == H
