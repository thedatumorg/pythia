"""Reading and validating user time series for the bench tools.

Accepted inputs (CSV path or DataFrame), detected automatically:

* **long**: ``date, cols, data`` (one row per time step and channel), optional ``id``
* **wide**: ``date`` plus one numeric column per channel, optional ``id``
* **single**: ``date`` plus exactly one numeric value column, optional ``id``

Everything is returned in pythia's long format ``id, date, cols, data``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LONG, WIDE, SINGLE = "long", "wide", "single"


class SeriesFormatError(ValueError):
    """The input does not look like a supported time-series table."""


# pandas offset aliases -> the spellings the pipeline maps to seasonal periods
_FREQ_CANON = {"W": "W", "Q": "QS", "QS": "QS", "M": "MS", "MS": "MS", "ME": "MS",
               "D": "D", "B": "D", "H": "h", "A": "YS", "AS": "YS", "Y": "YS", "YS": "YS", "YE": "YS"}


def normalize_freq(freq: str | None) -> str | None:
    """Map anchored pandas aliases (``W-SAT``, ``QS-OCT``, ``AS-JAN``...) to their base frequency."""
    if not freq:
        return freq
    base = freq.split("-")[0]
    num = "".join(ch for ch in base if ch.isdigit())
    unit = base[len(num):]
    canon = _FREQ_CANON.get(unit.upper(), unit)
    if unit.lower() in ("min", "t") or unit.upper() in ("T",):
        canon = "min"
    return f"{num}{canon}" if num and num != "1" else canon


def detect_format(df: pd.DataFrame, date_col: str = "date", id_col: str = "id") -> str:
    """Return ``"long"``, ``"wide"`` or ``"single"`` (raises SeriesFormatError otherwise)."""
    cols = set(df.columns)
    if date_col not in cols:
        raise SeriesFormatError(f"missing date column {date_col!r}; columns are {list(df.columns)} "
                                f"(use --date-col to name it)")
    if {"cols", "data"} <= cols:
        return LONG
    values = [c for c in df.columns if c not in (date_col, id_col)]
    if not values:
        raise SeriesFormatError("no value columns besides the date (and id) column")
    return SINGLE if len(values) == 1 else WIDE


def read_series(source, name: str | None = None, date_col: str = "date", id_col: str = "id",
                min_length: int | None = None):
    """Read and validate a time-series table.

    Parameters
    ----------
    source : str, Path or DataFrame
        CSV file or in-memory table in one of the supported formats.
    name : str, optional
        Series id when the input has no ``id`` column (default: file stem or ``"series"``).
    date_col, id_col : str
        Names of the timestamp and series-id columns.
    min_length : int, optional
        Minimum number of time steps per series (e.g. ``seq_len + horizon``).

    Returns
    -------
    (DataFrame, dict)
        Long-format frame ``id, date, cols, data`` and a summary
        (``format, freq, n_series, n_steps, channels``).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise SeriesFormatError(f"file not found: {path}")
        df = pd.read_csv(path)
        name = name or path.stem
    else:
        df = source.copy()
        name = name or "series"
    fmt = detect_format(df, date_col, id_col)

    dates = pd.to_datetime(df[date_col], errors="coerce")
    if dates.isna().any():
        bad = df.loc[dates.isna(), date_col].head(3).tolist()
        raise SeriesFormatError(f"{int(dates.isna().sum())} value(s) in {date_col!r} are not dates, e.g. {bad}")
    df = df.assign(**{date_col: dates})
    if id_col not in df.columns:
        df[id_col] = name

    if fmt == LONG:
        long = df.rename(columns={date_col: "date", id_col: "id"})[["id", "date", "cols", "data"]]
    else:
        value_cols = [c for c in df.columns if c not in (date_col, id_col)]
        long = df.melt(id_vars=[id_col, date_col], value_vars=value_cols, var_name="cols", value_name="data")
        long = long.rename(columns={date_col: "date", id_col: "id"})

    numeric = pd.to_numeric(long["data"], errors="coerce")
    bad = long.loc[numeric.isna() & long["data"].notna(), "cols"].unique().tolist()
    if bad:
        raise SeriesFormatError(f"non-numeric values in channel(s) {bad}")
    long = long.assign(data=numeric, cols=long["cols"].astype(str), id=long["id"].astype(str))

    dup = long.duplicated(["id", "date", "cols"])
    if dup.any():
        ex = long.loc[dup, ["id", "date", "cols"]].head(3).to_dict("records")
        raise SeriesFormatError(f"{int(dup.sum())} duplicated (id, date, channel) rows, e.g. {ex}")

    freqs, lengths = set(), []
    for sid, g in long.groupby("id"):
        steps = pd.DatetimeIndex(sorted(g["date"].unique()))
        if len(steps) < 3:
            raise SeriesFormatError(f"series {sid!r} has only {len(steps)} time step(s)")
        freq = pd.infer_freq(steps)
        if freq is None:
            raise SeriesFormatError(f"series {sid!r} has irregular timestamps; resample it to a fixed frequency "
                                    f"(e.g. df.set_index('date').resample('D').mean())")
        freqs.add(freq)
        lengths.append(len(steps))
        if min_length and len(steps) < min_length:
            raise SeriesFormatError(f"series {sid!r} has {len(steps)} steps; need at least {min_length} "
                                    f"(look-back + horizon)")
    if len(freqs) > 1:
        raise SeriesFormatError(f"series have different frequencies: {sorted(freqs)}")
    if long["data"].isna().all():
        raise SeriesFormatError("all values are missing")

    long = long.sort_values(["id", "date", "cols"]).reset_index(drop=True)
    info = dict(format=fmt, freq=normalize_freq(freqs.pop()), n_series=long["id"].nunique(),
                n_steps=min(lengths), channels=sorted(long["cols"].unique()))
    return long, info
