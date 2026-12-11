"""Collect benchmark result files into a leaderboard table."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pandas as pd

# metrics shown in the leaderboard, in order (others stay in the CSV)
SHOWN = ["mae", "mse", "mase", "smape", "q_crps", "q_wql", "q_coverage"]


def collect_results(results_dir) -> pd.DataFrame:
    """One row per (model, dataset, horizon) from every ``eval_metrics/*.json`` under ``results_dir``."""
    rows = []
    for path in glob.glob(os.path.join(str(results_dir), "**", "eval_metrics", "*.json"), recursive=True):
        if "_workspace" in Path(path).parts:
            continue
        with open(path) as f:
            r = json.load(f)
        metrics = r.get("average_metrics") or r.get("average_test_metrics") or {}
        rows.append({"model": r.get("model"), "dataset": r.get("dataset"), "pred_len": r.get("pred_len"),
                     "train_time_s": r.get("total_train_time"), "test_time_s": r.get("total_test_time"),
                     **metrics})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    sort = [c for c in ("dataset", "pred_len", "mae") if c in df.columns]
    return df.sort_values(sort).reset_index(drop=True)


def format_leaderboard(df: pd.DataFrame) -> str:
    """Compact text table: rank by MAE within each (dataset, horizon)."""
    cols = ["dataset", "pred_len", "model"] + [c for c in SHOWN if c in df.columns]
    t = df[cols].copy()
    if "mae" in t:
        t.insert(0, "rank", t.groupby(["dataset", "pred_len"])["mae"].rank(method="min").astype(int))
    return t.to_string(index=False, float_format=lambda v: f"{v:.4f}")
