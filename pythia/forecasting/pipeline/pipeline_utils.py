from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def check_tsb_data(
    df: pd.DataFrame,
    *,
    id_col: str = "id",
    date_col: str = "date",
    data_col: str = "data",
    feat_col: str = "cols",
    copy: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate and clean a long dataframe (no pivot).
    Ensures schema, coerces types, sorts, ffill/bfill, and returns metadata.
    """
    if copy:
        df = df.copy()

    # required cols
    for col in (date_col, data_col):
        if col not in df.columns:
            raise ValueError(f"Input df must contain '{col}' column.")

    # default cols if missing
    if feat_col not in df.columns:
        df[feat_col] = "y"
    if id_col not in df.columns:
        df[id_col] = "__default__"

    # types
    df.loc[:, data_col] = pd.to_numeric(df[data_col], errors="coerce")
    df.loc[:, date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # drop invalid
    df = df.dropna(subset=[date_col, data_col])

    # sort
    sort_cols = [id_col, date_col, feat_col]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    # ffill/bfill per (id, feature)
    # (column-wise; groupby.apply would drop the grouping columns under pandas >= 3)
    value_cols = [c for c in df.columns if c not in (id_col, feat_col)]
    grouped = df.groupby([id_col, feat_col], sort=False)
    df[value_cols] = grouped[value_cols].ffill()
    df[value_cols] = df.groupby([id_col, feat_col], sort=False)[value_cols].bfill()

    # --- meta calculations ---
    # features per id
    feats_by_id = df.groupby(id_col)[feat_col].nunique().to_dict()
    # ASSERT: same #features across all ids
    unique_feat_counts = set(feats_by_id.values())
    if len(unique_feat_counts) != 1:
        raise ValueError(
            "All series must have the same number of features. "
            f"Got per-id counts: {feats_by_id}"
        )
    num_features = unique_feat_counts.pop()

    timesteps_per_id = df.groupby(id_col)[date_col].nunique().to_dict()

    meta = {
        "n_rows": int(len(df)),
        "n_ids": int(df[id_col].nunique()),
        "num_features": int(num_features),
        "is_univariate": (num_features == 1),
        "timesteps_per_id": {k: int(v) for k, v in timesteps_per_id.items()},
        "id_col": id_col,
        "date_col": date_col,
        "data_col": data_col,
        "feat_col": feat_col,
    }

    # reorder columns: id, date, cols, data, (others…)
    left = [id_col, date_col, feat_col, data_col]
    df = df[left + [c for c in df.columns if c not in left]]

    return df, meta


if __name__ == "__main__":

    df = pd.DataFrame({
    "date": ["2021-01-01","2021-01-02","2021-01-03"],
    "data": [1.0, None, 3.0],
    "cols": ["y","y","y"]
    })

    clean_df, meta = check_tsb_data(df, id_col="ts_id")
    logger.info(clean_df.head())
    logger.info(meta)