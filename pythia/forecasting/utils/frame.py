"""Lightweight data-format helpers (pandas only).

Long format: one row per (id, date, channel) with columns ``id, date, cols, data``.
Wide format: one row per (id, date) with one column per channel.
"""
from typing import Literal

import pandas as pd


def long_to_wide(
    df: pd.DataFrame,
    id_col: str = "id",
    date_col: str = "date",
    feat_col: str = "cols",
    value_col: str = "data",
) -> pd.DataFrame:
    """
    Convert long format (id, date, feat, value) → wide format.
    """
    wide = df.pivot_table(
        index=[id_col, date_col],
        columns=feat_col,
        values=value_col,
    ).reset_index()

    wide.columns.name = None  # drop pivot index name
    return wide


def wide_to_long(
    df: pd.DataFrame,
    id_col: str = "id",
    date_col: str = "date",
    feat_col: str = "cols",
    value_col: str = "data",
) -> pd.DataFrame:
    """
    Convert wide format (id, date, feat1, feat2, …) → long format.
    """
    long = df.melt(
        id_vars=[id_col, date_col],
        var_name=feat_col,
        value_name=value_col,
    ).sort_values([id_col, date_col, feat_col]).reset_index(drop=True)

    return long


def detect_format(
    df: pd.DataFrame,
    id_col: str = "id",
    date_col: str = "date",
    feat_col: str = "cols",
    value_col: str = "data",
) -> Literal["long", "wide"]:
    """
    Detect whether a DataFrame is in long or wide format.
    """
    cols = set(df.columns)

    # Long format → must have feat_col and value_col
    if feat_col in cols and value_col in cols:
        return "long"

    # Wide format → multiple feature columns beyond id/date
    feature_candidates = [c for c in df.columns if c not in {id_col, date_col}]
    if feature_candidates:
        return "wide"

    raise ValueError("Could not determine format (no feature/value columns found).")
