"""Tests for pythia.bench input handling, bundled datasets and model listing helpers."""
import numpy as np
import pandas as pd
import pytest

import pythia.forecasting as pf
from pythia import datasets
from pythia.bench.data_io import SeriesFormatError, detect_format, normalize_freq, read_series

DATES = pd.date_range("2021-01-01", periods=30, freq="D")


def _wide():
    return pd.DataFrame({"date": DATES, "b": np.arange(30.0), "a": np.arange(30.0) * 2})


def test_formats_are_detected_and_converted_identically():
    wide = _wide()
    long = wide.melt(id_vars="date", var_name="cols", value_name="data")
    single = wide[["date", "a"]]
    assert detect_format(wide) == "wide" and detect_format(long) == "long" and detect_format(single) == "single"
    lw, iw = read_series(wide, name="s")
    ll, il = read_series(long, name="s")
    pd.testing.assert_frame_equal(lw, ll)
    assert iw["freq"] == "D" and iw["channels"] == ["a", "b"] and iw["n_steps"] == 30
    ls, is_ = read_series(single, name="s")
    assert is_["format"] == "single" and list(ls["cols"].unique()) == ["a"]


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.assign(date=["x"] + list(d["date"][1:])), "not dates"),
    (lambda d: d.drop(index=[3, 7, 11]), "irregular"),
    (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicated"),
    (lambda d: d.assign(a=["bad"] + list(d["a"][1:])), "non-numeric"),
    (lambda d: d.rename(columns={"date": "time"}), "missing date column"),
])
def test_invalid_inputs_raise_clear_errors(mutate, message):
    with pytest.raises(SeriesFormatError, match=message):
        read_series(mutate(_wide()), name="s")


def test_min_length_is_checked():
    with pytest.raises(SeriesFormatError, match="need at least"):
        read_series(_wide(), name="s", min_length=50)


@pytest.mark.parametrize("raw, canon", [("W-SAT", "W"), ("QS-OCT", "QS"), ("AS-JAN", "YS"), ("MS", "MS"),
                                        ("H", "h"), ("D", "D"), ("15T", "15min")])
def test_frequency_aliases_are_normalised(raw, canon):
    assert normalize_freq(raw) == canon


@pytest.mark.parametrize("name", ["airpassengers", "sunspots", "co2", "macro"])
def test_bundled_datasets_load_in_long_format(name):
    df = datasets.load_dataset(name)
    meta = datasets.DATASETS[name]
    assert list(df.columns) == ["id", "date", "cols", "data"]
    assert df["cols"].nunique() == meta["channels"]
    _, info = read_series(df, name=name)
    assert normalize_freq(info["freq"]) == normalize_freq(meta["freq"])


def test_list_models_filters():
    from test_package import _importable
    probabilistic = pf.list_models(probabilistic=True)
    assert _importable({"chronosbolt", "chronost5", "timesfm"}) <= set(probabilistic)
    assert set(pf.list_models(family="machine_learning", multivariate=False)) >= {"ridge", "svr"}
    with pytest.raises(ValueError):
        pf.list_models(family="nope")
