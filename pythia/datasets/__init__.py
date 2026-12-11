"""Small example datasets.

Every loader returns a long-format DataFrame with columns ``id, date, cols, data``
(one row per time step and channel), ready for any pythia forecaster or for
``pythia-bench``. :func:`list_datasets` describes what is available.

Bundled (public-domain sources, shipped with the package): ``airpassengers``,
``sunspots``, ``co2``, ``macro``. ``etth1`` is downloaded on first use (it is
distributed under CC BY-ND 4.0, so it is not redistributed with pythia).
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import pandas as pd

__all__ = ["list_datasets", "load_dataset", "load_airpassengers", "load_sunspots", "load_co2",
           "load_macro", "load_etth1", "DATASETS"]

_DATA_DIR = Path(__file__).parent / "data"

DATASETS = {
    "airpassengers": dict(
        file="airpassengers.csv", freq="MS", horizon=12, seq_len=24, channels=1,
        description="Monthly totals of international airline passengers, 1949-1960 (thousands).",
        source="Box & Jenkins, Time Series Analysis: Forecasting and Control (1976), Series G",
        license="published data, no licence stated"),
    "sunspots": dict(
        file="sunspots.csv", freq="YS", horizon=12, seq_len=48, channels=1,
        description="Yearly mean sunspot number, 1700-2008.",
        source="statsmodels.datasets.sunspots (Hoyt & Schatten / SIDC)", license="public domain"),
    "co2": dict(
        file="co2.csv", freq="W-SAT", horizon=52, seq_len=104, channels=1,
        description="Weekly atmospheric CO2 at Mauna Loa, 1958-2001 (ppm; gaps interpolated).",
        source="statsmodels.datasets.co2 (NOAA / Scripps)", license="public domain"),
    "macro": dict(
        file="macro.csv", freq="QS-OCT", horizon=8, seq_len=24, channels=5,
        description="US quarterly macro series 1959-2009: realgdp, realcons, realinv, cpi, unemp.",
        source="statsmodels.datasets.macrodata (US BEA / BLS / Federal Reserve)", license="public domain"),
    "etth1": dict(
        file=None, freq="h", horizon=96, seq_len=336, channels=7,
        url="https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        description="Hourly electricity transformer load and oil temperature, 2016-2018 (7 channels).",
        source="Zhou et al., Informer (AAAI 2021), https://github.com/zhouhaoyi/ETDataset",
        license="CC BY-ND 4.0 (downloaded on first use, not redistributed)"),
}


def list_datasets() -> pd.DataFrame:
    """Table of available datasets with their frequency, default horizon and licence."""
    rows = [{"name": n, **{k: v for k, v in m.items() if k not in ("file", "url")}} for n, m in DATASETS.items()]
    return pd.DataFrame(rows).set_index("name")


def _cache_dir() -> Path:
    d = Path(os.environ.get("PYTHIA_DATA_HOME", Path.home() / ".cache" / "pythia"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _with_id(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df.insert(0, "id", name)
    return df[["id", "date", "cols", "data"]].sort_values(["date", "cols"]).reset_index(drop=True)


def load_dataset(name: str) -> pd.DataFrame:
    """Load a dataset by name (see :func:`list_datasets`) as a long-format DataFrame."""
    key = name.lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Available: {', '.join(DATASETS)}")
    meta = DATASETS[key]
    if meta["file"] is not None:
        return _with_id(pd.read_csv(_DATA_DIR / meta["file"]), key)
    # downloaded datasets (cached under $PYTHIA_DATA_HOME or ~/.cache/pythia)
    path = _cache_dir() / f"{key}.csv"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(meta["url"], tmp)
        tmp.replace(path)
    wide = pd.read_csv(path)
    long = wide.melt(id_vars="date", var_name="cols", value_name="data")
    return _with_id(long, key)


def load_airpassengers() -> pd.DataFrame:
    """Monthly airline passengers 1949-1960 (univariate, 144 steps)."""
    return load_dataset("airpassengers")


def load_sunspots() -> pd.DataFrame:
    """Yearly sunspot numbers 1700-2008 (univariate, 309 steps)."""
    return load_dataset("sunspots")


def load_co2() -> pd.DataFrame:
    """Weekly Mauna Loa CO2 1958-2001 (univariate, 2284 steps)."""
    return load_dataset("co2")


def load_macro() -> pd.DataFrame:
    """US quarterly macro data 1959-2009 (multivariate, 5 channels, 203 steps)."""
    return load_dataset("macro")


def load_etth1() -> pd.DataFrame:
    """ETTh1 (multivariate, 7 channels, 17,420 hourly steps); downloaded and cached on first use."""
    return load_dataset("etth1")
