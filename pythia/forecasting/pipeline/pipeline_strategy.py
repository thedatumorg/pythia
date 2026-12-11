# pipeline/pipeline_strategy.py
from __future__ import annotations
import os
import gc
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, List, Callable, Tuple
import time
import copy
import numpy as np
import pandas as pd

from pathlib import Path

from ..data.data_utils import split_time, calculate_sampling_rate_train, calculate_sampling_rate_test  

from ..evaluate.eval_function import (
    default_evaluation_metrics,
    default_quantile_metrics,
    evaluate_model,
    evaluate_quantiles,
    optional_evaluation_metrics,
    optional_quantile_metrics,
)
from ..evaluate.metrics import mase_denominators, rmsse_denominators

from .pipeline_utils import check_tsb_data
from .normalizer import MultiSeriesNormalizer
from .rolling_strategy import RollingSampler
import logging

logger = logging.getLogger(__name__)


def _empty_cuda_cache():
    """Release cached GPU memory; a no-op without PyTorch (statistical / ML models)."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

Metric = Callable[[np.ndarray, np.ndarray], float]

def _mse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def _mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def calculate_average_metrics(results):
    """Calculate average metrics across all files"""
    avg_metrics = {}
    if results:
        # union of keys across series, so a metric skipped in some series (e.g. MASE) is kept
        metrics_keys = dict.fromkeys(
            key for r in results if r and "metrics" in r for key in r["metrics"]
        )
        for key in metrics_keys:
            values = [r["metrics"].get(key, 0) for r in results if r and "metrics" in r and key in r["metrics"]]
            if values:
                avg_metrics[key] = float(sum(values) / len(values))
    return avg_metrics

def calculate_mean_metrics_list(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Calculate the average of metrics from a list of metric dictionaries.
    Input: [{"mse": 1.2, "mae": 0.5}, {"mse": 1.4, "mae": 0.6}]
    Output: {"mse": 1.3, "mae": 0.55}
    """
    if not metrics_list:
        return {}
    
    # 1. Get all available metric keys across series (union)
    keys = dict.fromkeys(key for m in metrics_list for key in m)
    
    avg_metrics = {}
    for key in keys:
        # 2. Extract values for this key across all series
        values = [m[key] for m in metrics_list if key in m]
        if values:
            # 3. Compute the mean and ensure it's a native float for JSON serialization
            avg_metrics[key] = float(np.mean(values))
            
    return avg_metrics

# def save_results(results, output_dir, dataset_name, model_name):
#     """Save forecasting results to a JSON file"""
#     class NumpyEncoder(json.JSONEncoder):
#         def default(self, obj):
#             if isinstance(obj, np.integer):
#                 return int(obj)
#             elif isinstance(obj, np.floating):
#                 return float(obj)
#             elif isinstance(obj, np.ndarray):
#                 return obj.tolist()
#             return super(NumpyEncoder, self).default(obj)
    
#     result_file = os.path.join(output_dir, f"{dataset_name}--{model_name}.json")
#     with open(result_file, 'w') as f:
#         json.dump(results, f, indent=2, cls=NumpyEncoder)
    
#     print(f"Results saved to {result_file}")
#     print(f"Processed {len(results['files_processed'])} files")
#     print(f"Average metrics: {results['average_metrics']}")



def save_benchmark_results(results, pred_df, true_df, output_root, dataset_name, model_name, group_name=None):
    """
    Standard Benchmark Storage Logic:
    - JSON metrics are saved to 'eval_metrics' (optimized for fast aggregation and HPO analysis).
    - Parquet raw data is saved to 'raw_outputs' (optimized for visualization and detailed case studies).
    """
    
    # 1. Initialize directory structure following academic benchmarking standards
    metric_dir = os.path.join(output_root, "eval_metrics")
    raw_out_dir = os.path.join(output_root, "raw_outputs")
    
    os.makedirs(metric_dir, exist_ok=True)
    os.makedirs(raw_out_dir, exist_ok=True)

    # Construct a unified file prefix for cross-referencing
    if group_name is None:
        file_prefix = f"{dataset_name}--{model_name}"
    else:
        file_prefix = f"{group_name}--{dataset_name}--{model_name}"

    # 2. Save Lightweight Metrics (JSON)
    class NumpyEncoder(json.JSONEncoder):
        """Custom encoder to handle Numpy types in JSON serialization."""
        def default(self, obj):
            if isinstance(obj, (np.integer, np.int64)): return int(obj)
            if isinstance(obj, (np.floating, np.float32, np.float64)): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return super(NumpyEncoder, self).default(obj)

    metric_file = os.path.join(metric_dir, f"{file_prefix}.json")
    with open(metric_file, 'w') as f:
        # Note: Ensure 'results' includes normalized metrics relative to S-Naive before calling
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    # 3. Save Heavyweight Forecast Data (Parquet)
    if pred_df is not None and true_df is not None:
        # Tag data types for easier post-hoc filtering
        pred_df['data_type'] = 'pred'
        true_df['data_type'] = 'true'
        
        # Performance optimization for 1B scale: 
        # Concatenate and reset index while maintaining float32 precision to save disk space
        combined_df = pd.concat([pred_df, true_df], axis=0).reset_index(drop=True)
        
        raw_out_file = os.path.join(raw_out_dir, f"{file_prefix}.parquet")
        
        # Using pyarrow engine with snappy compression for optimal I/O speed
        combined_df.to_parquet(
            raw_out_file, 
            index=False, 
            engine='pyarrow', 
            compression='snappy'
        )
        
    logger.info(f"metrics -> {metric_file}", extra={"tag": "output"})
    if pred_df is not None:
        logger.info(f"raw outputs -> {raw_out_file}", extra={"tag": "output"})
    avg = {}
    if isinstance(results, dict):
        # test-only runs store average_metrics; eval_target=val runs store val and test averages
        split = "test" if str(dataset_name).endswith("_test") else "val"
        avg = results.get("average_metrics") or results.get(f"average_{split}_metrics") or {}
    shown = " ".join(f"{k.upper()}={avg[k]:.4f}" for k in ("mae", "mse", "mase", "smape") if isinstance(avg.get(k), (int, float)))
    logger.info(f"{model_name} | {dataset_name} | pred_len={results.get('pred_len') if isinstance(results, dict) else '?'} | {shown}", extra={"tag": "done"})

# Example Usage:
# save_benchmark_results(metrics_dict, p_df, t_df, "./Experiments", "ETTH1", "DLinear", "MTS_HighFreq")


@dataclass
class SingleSeriesPipeline:
    """
    Train-once single-series pipeline that accepts a FULL dataframe (multiple ids)
    and iterates internally over each id (series). Aggregates per-series results.

    Family-specific split policy:
      - DL:    split_time(..., seq_len=sequence_length)   # preserve context
      - stats: split_time(..., seq_len=None) -> also returns split_time_index

    Expected columns in `full_df`: ['id', 'date', 'y', (optional) 'cols', ...]
    """
    forecaster: Any           # returns a fresh forecaster per series
    dataset_config: Dict[str, Any]
    eval_config: Dict[str, Any]
    model_family: str = "dl"                        # "dl" | "stats"
    metrics: Optional[List[Metric]] = None
    backend: Any = None                             # reserved for future parallelization
    id_col: str = "id"
    date_col: str = "date"
    keep_predictions: bool = False                  # set True to store per-series y_pred/y_true
    eval_target: str = "test"                            # "val" or "test" to specify evaluation target
    resolved_configs_bundle: Optional[Dict[str, Any]] = None  # for logging the resolved configs used in this run

    def _infer_num_features(self, df: pd.DataFrame) -> int:
        return int(df["cols"].nunique()) if "cols" in df.columns else 1

    @staticmethod
    def _calculate_seaonal_period(freq: str) -> int:
        """Match the seasonal-period mapping used by Naive Seasonal."""
        freq_upper = freq.upper()
        if freq_upper in ["H", "1H"]:
            return 24
        if freq_upper in ["30MIN", "30T"]:
            return 48
        if freq_upper in [
            "15MIN", "15T", "10MIN", "10T", "5MIN", "5T", "1MIN"
        ]:
            return 12
        if freq_upper == "D":
            return 7
        if freq_upper in ["W", "W-FRI", "W-SUN", "W-MON"]:
            return 4
        if freq_upper in ["MS", "M"]:
            return 12
        if freq_upper in ["Q", "QS"]:
            return 4
        return 1

    def calculate_mase_denominators(
        self,
        normalized_series_df: pd.DataFrame,
        seasonal_period: int,
    ) -> pd.Series:
        """Return one fixed MASE denominator per channel for one series ID.

        ``normalized_series_df`` must be the complete normalized series in the
        pipeline's long format: id, date, cols, data.
        """
        required_columns = {self.id_col, self.date_col, "cols", "data"}
        missing_columns = required_columns.difference(normalized_series_df.columns)
        if missing_columns:
            raise ValueError(
                "Cannot calculate MASE denominators; missing column(s): "
                f"{sorted(missing_columns)}"
            )
        if seasonal_period < 1:
            raise ValueError("seasonal_period must be a positive integer.")

        series_ids = normalized_series_df[self.id_col].drop_duplicates().tolist()
        if len(series_ids) != 1:
            raise ValueError(
                "calculate_mase_denominators expects exactly one series ID, "
                f"but received {len(series_ids)}: {series_ids[:5]}"
            )

        n_steps = normalized_series_df[self.date_col].nunique()
        if n_steps <= seasonal_period:
            raise ValueError(
                f"Cannot calculate MASE denominator for series id={series_ids[0]}: "
                f"T={n_steps} must be greater than "
                f"seasonal_period={seasonal_period}."
            )
        # single definition shared with evaluate_model(history=...)
        return mase_denominators(
            normalized_series_df.rename(columns={self.date_col: "date"})[["date", "cols", "data"]],
            seasonal_period,
        )

    def _compute_series_mase_denominators(
        self, normalized_series_df: pd.DataFrame, sid: str
    ) -> Tuple[pd.Series, int]:
        """Compute and print per-channel MASE denominators for one normalized series."""
        # use the dataset frequency (not forecaster.freq) so the period matches
        # StatisticalForecaster / result_recal for every model
        frequency = self.dataset_config["frequency"]
        seasonal_period = self._calculate_seaonal_period(frequency)
        logger.debug(f"freq={frequency} | seasonal_period={seasonal_period}")
        mase_denominators = self.calculate_mase_denominators(
            normalized_series_df,
            seasonal_period,
        )

        logger.debug(f"MASE denominators for series id={sid} "
            f"(seasonal_period={seasonal_period}):")
        for channel, denominator in mase_denominators.items():
            logger.debug(f"  channel={channel!r} | denominator={denominator:.12g}")

        return mase_denominators, seasonal_period

    def _extra_metrics(self):
        """Metrics requested on top of the defaults via eval_config["extra_metrics"]
        (list or comma-separated string): point metrics from optional_evaluation_metrics
        and quantile metrics from optional_quantile_metrics. Returns (point_extra, quantile_extra).
        (Benchmark-relative metrics need a benchmark forecast and are not available here.)"""
        extra = self.eval_config.get("extra_metrics") or []
        if isinstance(extra, str):
            extra = [m.strip() for m in extra.split(",") if m.strip()]
        unknown = set(extra) - set(optional_evaluation_metrics) - set(optional_quantile_metrics)
        if unknown:
            raise ValueError(f"Unknown extra_metrics {sorted(unknown)}; choose from "
                             f"{optional_evaluation_metrics + optional_quantile_metrics}")
        return ([m for m in extra if m not in optional_quantile_metrics],
                [m for m in extra if m in optional_quantile_metrics])

    def _series_rmsse_denominators(self, normalized_series_df, seasonal_period):
        """RMSSE denominators on the same normalized series and period as MASE (only if requested)."""
        if "rmsse" not in self._extra_metrics()[0]:
            return None
        return rmsse_denominators(
            normalized_series_df.rename(columns={self.date_col: "date"})[["date", "cols", "data"]],
            seasonal_period,
        )

    def _point_metrics(self, trues_arr, preds_arr, mase_scale, rmsse_scale=None):
        point_extra, _ = self._extra_metrics()
        if not point_extra:
            return evaluate_model(trues_arr, preds_arr, mase_scale=mase_scale)
        return evaluate_model(trues_arr, preds_arr, mase_scale=mase_scale, rmsse_scale=rmsse_scale,
                              selected_metrics=default_evaluation_metrics + point_extra)

    def _quantile_metrics(self, trues_arr, q_pred, q_levels, mase_scale):
        _, quantile_extra = self._extra_metrics()
        if not quantile_extra:
            return evaluate_quantiles(trues_arr, q_pred, q_levels)
        return evaluate_quantiles(trues_arr, q_pred, q_levels, mase_scale=mase_scale,
                                  selected_metrics=default_quantile_metrics + quantile_extra)

    @staticmethod
    def _align_mase_denominators(
        mase_denominators: pd.Series, feat_cols: List[str], sid: str
    ) -> np.ndarray:
        """Align denominators to the channel axis of preds/trues by channel name."""
        denominators = mase_denominators.rename(index=str)
        feat_cols = [str(c) for c in feat_cols]
        if set(denominators.index) != set(feat_cols):
            raise ValueError(
                f"MASE channel mismatch for series id={sid}: "
                f"denominators={sorted(denominators.index)}, outputs={sorted(feat_cols)}"
            )
        return denominators.reindex(feat_cols).to_numpy(dtype=np.float64)

    def _time_split(
        self, df: pd.DataFrame, test_ratio: float, seq_len: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[int]]:
        if str(self.model_family).lower() == "stats":
            train_val_df, test_df, split_idx = split_time(df, 
                                                          ratio=test_ratio, 
                                                          seq_len=None)
            return train_val_df, test_df, int(split_idx)
        else:
            train_val_df, test_df = split_time(df, 
                                               ratio=test_ratio, 
                                               seq_len=seq_len)
            return train_val_df, test_df, None
        
    def _get_split_ratio(self, pred_len: int) -> None:

        # initialize the train/val/test ratio
        self.train_ratio = float(self.eval_config.get("train_ratio", 0.6))
        self.val_ratio  = float(self.eval_config.get("val_ratio", 0.2))
        self.test_ratio = float(self.eval_config.get("test_ratio", 0.2))

        logger.debug("Initial split ratios - Train: {:.2f}, Val: {:.2f}, Test: {:.2f}".format(self.train_ratio, self.val_ratio, self.test_ratio))

        # update test ratio for fixed forecasting
        if self.test_ratio == 1:
            self.test_ratio = pred_len  # interpret test_ratio=1 as using pred_len for test split
            self.val_ratio = self.test_ratio  # set val_ratio the same for train/val split

        elif self.test_ratio > 1:
            self.test_ratio = int(self.test_ratio)
            self.val_ratio = self.test_ratio

        # update val ratio for train/val split recalculation
        if self.val_ratio < 1:
            self.val_ratio = self.val_ratio / (self.train_ratio + self.val_ratio)

        logger.debug("Adjusted split ratios - Train: {:.2f}, Val: {:.2f}, Test: {:.2f}".format(self.train_ratio, self.val_ratio, self.test_ratio))
    
        return
    
    def _get_seq_len(self, ts_len, pred_len) -> None:

        # get sequence length
        if str(self.model_family).lower() == "stats":
            self.seq_len = None
        else:
            self.seq_len = self.dataset_config.get("sequence_length", 24)

            if self.seq_len < 5 and self.seq_len > 0:
                self.seq_len = int(pred_len * self.seq_len)  # interpret as ratio if between 0 and 5
            seq_len = min(self.seq_len, ts_len-3*pred_len, (ts_len*0.6)-pred_len)  # ensure seq_len is not too large for short series
            if seq_len != self.seq_len:
                logger.info(f"Adjusted sequence length from {self.seq_len} to {seq_len} based on series length {ts_len} and pred_len {pred_len}.", extra={"tag": "data-config"})
                self.seq_len = seq_len

            if self.seq_len < pred_len:
                raise ValueError(f"Sequence length {self.seq_len} is too short relative to prediction length {pred_len} for series length {ts_len}. Consider reducing the pred_len or using a smaller sequence_length ratio in the dataset config.")


    def run(
        self,
        full_df: pd.DataFrame,
        *,
        dataset_name: str,
        model_name: str,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        return_results: bool = True,
        config_id: str = "default",
        ) -> Dict[str, Any]:
        
        if self.eval_target.lower() in ["val", "validate"]:
            return self.run_val(full_df, dataset_name=dataset_name, model_name=model_name, output_dir=output_dir, seed=seed, return_results=return_results, config_id=config_id)
        elif self.eval_target.lower() in ["test", "evaluate"]:
            return self.run_test(full_df, dataset_name=dataset_name, model_name=model_name, output_dir=output_dir, seed=seed, return_results=return_results, config_id=config_id)
        else:
            raise ValueError(f"Invalid eval_target: {self.eval_target}. Must be 'val', 'validate', 'test', or 'evaluate'.")

    
    def run_test(
        self,
        full_df: pd.DataFrame,
        *,
        dataset_name: str,
        model_name: str,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        return_results: bool = True,
        config_id: str = "default"
        ) -> Dict[str, Any]:
        
        # initialize config and result dict (go through the sid one by one)
        # num_features = self._infer_num_features(full_df)

        # save the raw forecaster
        self.forecaster_unfitted = copy.deepcopy(self.forecaster)

        all_results: Dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "pred_len": 0,
            "seq_len": 0,
            "files_processed": [],        # here: series ids
            "total_train_time": 0.0,
            "total_test_time": 0.0,
            "per_file_results": [],       # per-series dicts
            "num_features": 0
        }
        logger.debug("evaluation: eval_target=test")

        # iterate each id (single-series per loop)
        series_ids = full_df[self.id_col].drop_duplicates().tolist()

        # 1. Initialize lists to collect DataFrames before the series loop
        all_series_preds = []
        all_series_trues = []

        # initalize sampling rate
        sampling_rate_train = 0
        sampling_rate_test = 0
        max_series_per_dataset = self.eval_config.get("max_series_per_dataset", len(series_ids))

        for i, sid in enumerate(series_ids):
            
            # # already processed the max_series in run_pipeline, can skip the rest for efficiency during debugging
            # if i >= max_series_per_dataset:
            #     print(f"Reached max_series_per_dataset limit ({max_series_per_dataset}). Stopping further processing of series.")
            #     break
            
            # reinitialize the forecaster for each series
            self.forecaster = copy.deepcopy(self.forecaster_unfitted)
            
            # load series data
            series_df = full_df[full_df[self.id_col] == sid].copy()

            # check num_features or n_channels (update for each series in case of heterogeneous feature structure across series)
            num_features = self._infer_num_features(series_df)
            all_results["num_features"] = num_features  # update num_features 
            self.forecaster.num_features = num_features  # ensure forecaster is updated with the correct number of features for the current series
            self.forecaster.model = self.forecaster._initialize_model() # update model with the correct num_features

            if "etth" in sid.lower():
                series_df = series_df.iloc[:100800,:]
                logger.info("Truncate the ETT data to be consistent with literature.", extra={"tag": "data-meta"})

            # check data matches the long format (id, date, cols, data)
            series_df, meta_info = check_tsb_data(series_df, id_col='id')
            logger.debug(f"Processing {i}-th series id={sid},  with {num_features} features, shape {series_df.shape}.")

            logger.debug("last rows:\n" + series_df.tail(5).to_string())
            
            # fetch train/val/test ratio and seq_len
            self.pred_len = self.forecaster.pred_len
            self._get_split_ratio(self.pred_len)
            ts_len = series_df['date'].nunique()
            
            
            # check sequence length and adjust if necessary
            self._get_seq_len(ts_len, self.pred_len)
            self.forecaster.seq_len = self.seq_len  # ensure forecaster is updated with any adjusted seq_len

            all_results["pred_len"] = self.pred_len
            all_results["seq_len"] = self.seq_len

            # normalize the data (fit on train and transform entire series)
            normalizer = MultiSeriesNormalizer(scaler_type="standard") # pre-normalize for all methods
            series_df = normalizer.fit_transform(series_df, train_ratio=self.train_ratio)

            # fixed per-channel MASE denominators on the full normalized series
            mase_denominators, seasonal_period = self._compute_series_mase_denominators(series_df, sid)
            rmsse_denominators_ = self._series_rmsse_denominators(series_df, seasonal_period)

            # split into train_val/test df
            train_val_df, test_df, split_idx = self._time_split(series_df,
                                                                self.test_ratio, 
                                                                self.seq_len)

            logger.info(f"series {i} ({sid}) | {series_df['date'].nunique()} steps x {series_df['cols'].nunique()} channel(s) | "

                        f"seasonal_period={seasonal_period} | split={self.train_ratio:.2f}/{self.val_ratio:.2f}/{self.test_ratio:.2f} | "

                        f"train+val={train_val_df['date'].nunique()} steps | test input={test_df['date'].nunique()} steps", extra={"tag": "data-meta"})

            logger.info("training started", extra={"tag": "train"})
            # non-overlapping sampling strategy for efficient evaluation
            if sampling_rate_train == 0:  # only calculate for the first series, then reuse the same rate for subsequent series to ensure consistency in training efficiency across series
                sampling_rate_train = calculate_sampling_rate_train(ts_len, 
                                                    self.dataset_config.get("dataset"),
                                                    self.forecaster.pred_len,
                                                    mode=self.eval_config.get("train_sampling_type", "preset3"),
                                                    override_rate=self.eval_config.get("sampling_rate_train", None)
                                                    )


            self.forecaster.sampling_rate = sampling_rate_train # overwrite

            logger.debug(f"Tune train sampling rate to {sampling_rate_train}")

            # set up sampler for efficient rolling training and evaluation
            sampler_train = RollingSampler(mode=self.eval_config.get("sampling_mode", "even"), 
                                           sampling_rate=sampling_rate_train)

            # I. train
            t0 = time.time()
            self.forecaster.fit(train_val_df, 
                                val_ratio=self.val_ratio,
                                norm=False,
                                rolling_strategy=sampler_train)
            train_time = time.time() - t0

            logger.info(f"training done in {train_time:.2f}s | sampling_rate={sampling_rate_train}", extra={"tag": "train"})

            # II. predict

            logger.info("testing started", extra={"tag": "test"})

            if sampling_rate_test == 0:  # only calculate for the first series, then reuse the same rate for subsequent series to ensure consistency in evaluation efficiency across series
                sampling_rate_test = calculate_sampling_rate_test(ts_len, 
                                                    self.dataset_config.get("dataset"),
                                                    self.forecaster.pred_len,
                                                    mode=self.eval_config.get("test_sampling_type", "half-overlapping"),  # default to more thorough sampling for testing if not specified
                                                    override_rate=self.eval_config.get("sampling_rate_test", None)
                                                    )

            logger.debug(f"ts_len: {ts_len}, pred_len: {self.pred_len}, sampling rate test: {sampling_rate_test}")


            self.forecaster.sampling_rate = sampling_rate_test # overwrite

            logger.debug(f"Tune test sampling rate to {sampling_rate_test}")

            # set up sampler for efficient rolling training and evaluation
            sampler_test = RollingSampler(mode=self.eval_config.get("sampling_mode", "even"), 
                                          sampling_rate=sampling_rate_test)

            t1 = time.time()
            y_pred, y_true = self.forecaster.rolling_predict(test_df,
                                                     rolling_strategy=sampler_test,
                                                     norm=False,
                                                     return_type="dataframe")  # array or dataframe
            
            test_time = time.time() - t1

            logger.info(f"testing done in {test_time:.2f}s | {len(y_pred)} window(s) | sampling_rate={sampling_rate_test}", extra={"tag": "test"})

            # 2. Append the current series results to our collection
            all_series_preds.append(y_pred)
            all_series_trues.append(y_true)

            # # return_type is array
            # metrics = evaluate_model(y_true, y_pred)

            # return_type is dataframe
            # feature columns (exclude id and fct)
            feat_cols = [c for c in y_pred.columns if c not in ("id", "fct", "date")]
            preds_arr = np.stack([np.stack(y_pred[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
            trues_arr = np.stack([np.stack(y_true[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
            mase_scale = self._align_mase_denominators(mase_denominators, feat_cols, sid)

            if not np.isfinite(preds_arr).all():
                logger.warning("model produced NaN/Inf predictions", extra={"tag": "test"})
                # replace NaN/Inf with large finite numbers to allow metric calculation to proceed
                preds_arr = np.nan_to_num(preds_arr, nan=0.0, posinf=1e10, neginf=-1e10)

            rmsse_scale = (None if rmsse_denominators_ is None
                           else self._align_mase_denominators(rmsse_denominators_, feat_cols, sid))
            metrics = self._point_metrics(trues_arr, preds_arr, mase_scale, rmsse_scale)

            # quantile metrics when the forecaster was created with quantiles=[...]
            q_levels = getattr(self.forecaster, "quantiles", None)
            q_pred = getattr(self.forecaster, "last_quantile_preds_", None)
            if q_levels and q_pred is not None:
                if q_pred.shape[:-1] == trues_arr.shape:
                    q_metrics = self._quantile_metrics(trues_arr, q_pred, q_levels, mase_scale)
                    metrics.update({f"q_{k}": v for k, v in q_metrics.items()})
                else:
                    logger.warning(f"quantile forecasts {q_pred.shape} do not match ground truth "
                                   f"{trues_arr.shape}; quantile metrics skipped", extra={"tag": "metric"})

            logger.debug(f"Predictions shape: {preds_arr.shape}, True values shape: {trues_arr.shape}")

            logger.debug("prediction preview:\n" + y_pred.head().to_string())


            # # save dataloader input for debugging
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-X_train.npy", self.forecaster.X_train)
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-y_train.npy", self.forecaster.y_train)

            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-X_val.npy", self.forecaster.X_val)
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-y_val.npy", self.forecaster.y_val)

            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-X_test.npy", self.forecaster.X_test)
            # np.save(f"debug_data/{dataset_name}-{sid}-{model_name}-y_test.npy", self.forecaster.y_test)

            # Convert numpy values to Python native types for JSON serialization
            metrics_dict = {k: float(v) for k, v in metrics.items() if v is not None}

            # get results
            file_result: Dict[str, Any] = {
                "file": str(sid),  # keep the same key name as your example loop
                "train_time": float(train_time),
                "test_time": float(test_time),
                "metrics": metrics_dict,
                "seasonal_period": int(seasonal_period),
                "n_zero_mase_denominators": int((mase_scale == 0).sum()),
            }
            if split_idx is not None:
                file_result["split_time_index"] = int(split_idx)
            if self.keep_predictions:
                # convert (Series/arrays) to lists for JSON safety
                file_result["y_true"] = np.asarray(y_true).tolist()
                file_result["y_pred"] = np.asarray(y_pred).tolist()

            # aggregate
            all_results["files_processed"].append(file_result["file"])
            all_results["total_train_time"] += file_result["train_time"]
            all_results["total_test_time"] += file_result["test_time"]
            all_results['sampling_rate_train'] = sampling_rate_train
            all_results['sampling_rate_test'] = sampling_rate_test
            all_results["per_file_results"].append(file_result)

            # cleanup to free memory before next iteration
            if hasattr(self.forecaster, 'model') and self.forecaster.model is not None:
                del self.forecaster.model
                self.forecaster.model = None  
            
            gc.collect()
            _empty_cuda_cache()

        # average metrics across series
        all_results["average_metrics"] = calculate_average_metrics(all_results["per_file_results"])

        # 3. After the loop, concatenate all series (raw output) into single DataFrames
        final_pred_df = pd.concat(all_series_preds, axis=0).reset_index(drop=True)
        final_true_df = pd.concat(all_series_trues, axis=0).reset_index(drop=True)

        sampling_rate_id = f"train{sampling_rate_train}_test{sampling_rate_test}"

        output_dir = os.path.join(output_dir, model_name, dataset_name, config_id, sampling_rate_id, str(seed))
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # save config info 
        config_save_dir = os.path.join(output_dir, "config_info")
        os.makedirs(config_save_dir, exist_ok=True)
        self.resolved_configs_bundle["eval_config"]["sampling_rate_train"] = sampling_rate_train # update eval config's sampling info to save 
        self.resolved_configs_bundle["eval_config"]["sampling_rate_test"] = sampling_rate_test # update eval config's sampling info to save
        with open(os.path.join(config_save_dir, "running_config.json"), "w") as f:
            json.dump(self.resolved_configs_bundle, f, indent=4)

        # Save results
        save_benchmark_results(all_results, final_pred_df, final_true_df, output_dir, dataset_name, model_name)

        return all_results if return_results else {}

    def run_val(
        self,
        full_df: pd.DataFrame,
        *,
        dataset_name: str,
        model_name: str,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        return_results: bool = True,
        config_id: str = "default"
        ) -> Dict[str, Any]:
        """
        Runs the full pipeline: training, validation evaluation, and test evaluation.
        Collects and saves both validation and testing results.
        """
        logger.debug("evaluation: eval_target=val")
        
        # Initialize basic info
        num_features = self._infer_num_features(full_df)
        self.forecaster_unfitted = copy.deepcopy(self.forecaster)

        all_results: Dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "pred_len": 0,
            "seq_len": 0,
            "files_processed": [],        # here: series ids
            "total_train_time": 0.0,
            "total_val_time": 0.0,        # Added validation time tracking
            "total_test_time": 0.0,
            "per_file_results": [],       # per-series dicts
            "num_features": int(num_features)
        }

        # iterate each id (single-series per loop)
        series_ids = full_df[self.id_col].drop_duplicates().tolist()

        # Initialize collections for both validation and testing
        all_series_val_preds, all_series_val_trues = [], []
        all_series_test_preds, all_series_test_trues = [], []

        # initalize sampling rate and max series limit (for debugging efficiency)
        sampling_rate_train = 0
        sampling_rate_test = 0
        max_series_per_dataset = self.eval_config.get("max_series_per_dataset", len(series_ids))

        for i, sid in enumerate(series_ids):

            # # already processed the max_series in run_pipeline, can skip the rest for efficiency during debugging
            # if i >= max_series_per_dataset:
            #     print(f"Reached max_series_per_dataset limit ({max_series_per_dataset}). Stopping further processing of series.")
            #     break

            # if "MFH" in sid or "AGTC" in sid or "AMRS" in sid or "AVXL" in sid or "ARKG" in sid or "SLGG" in sid or "SLS" in sid or " SIMO" in sid or "VPG" in sid or "VTNR" in sid or "VPV" in sid or 'ISD' in sid or 'ISNS' in sid or "3_SCHOOL AND OFFICE SUPPLIES" in sid or "53_BREAD_BAKERY" in sid or "53_CLEANING" in sid:
            
            # or "FloodModeling1_TRAIN_179" in sid or "FloodModeling2_TEST_137" in sid or "FloodModeling2_TEST_143" in sid or "FloodModeling3_TRAIN_364" in sid or "FloodModeling1_TRAIN_226" in sid or "FloodModeling2_TEST_18" in sid or "FloodModeling3_TRAIN_373" in sid or "FloodModeling1_TRAIN_236" in sid or "FloodModeling2_TEST_147" in sid or "FloodModeling3_TRAIN_408" in sid:
                # continue

            # Reinitialize the forecaster for each series to ensure independence
            self.forecaster = copy.deepcopy(self.forecaster_unfitted)
            series_df = full_df[full_df[self.id_col] == sid].copy()

            # check num_features or n_channels (update for each series in case of heterogeneous feature structure across series)
            num_features = self._infer_num_features(series_df)
            all_results["num_features"] = num_features  # update num_features 
            self.forecaster.num_features = num_features  # ensure forecaster is updated with the correct number of features for the current series
            self.forecaster.model = self.forecaster._initialize_model() # update model with the correct num_features

            # Handle specific datasets (e.g., ETT truncation)
            if "etth" in sid.lower():
                series_df = series_df.iloc[:100800,:]
                logger.info(f"Truncate ETT data for {sid}", extra={"tag": "data-meta"})

            # Format check and config retrieval
            series_df, meta_info = check_tsb_data(series_df, id_col='id')
            self.pred_len = self.forecaster.pred_len
            self._get_split_ratio(self.pred_len)
            ts_len = series_df['date'].nunique()
            

            # check sequence length and adjust if necessary
            self._get_seq_len(ts_len, self.pred_len)
            self.forecaster.seq_len = self.seq_len  # ensure forecaster is updated with any adjusted seq_len

            all_results["pred_len"] = self.pred_len
            all_results["seq_len"] = self.seq_len

            # Normalization based on training set
            normalizer = MultiSeriesNormalizer(scaler_type="standard")
            series_df = normalizer.fit_transform(series_df, train_ratio=self.train_ratio)

            # fixed per-channel MASE denominators on the full normalized series (shared by val/test)
            mase_denominators, seasonal_period = self._compute_series_mase_denominators(series_df, sid)
            rmsse_denominators_ = self._series_rmsse_denominators(series_df, seasonal_period)

            # Time-based splitting: series -> [train_val, test]
            train_val_df, test_df, split_test_idx = self._time_split(series_df, self.test_ratio, self.seq_len)
            # Time-based splitting: train_val -> [train, val]
            train_df, val_df, split_val_idx = self._time_split(train_val_df, self.val_ratio, self.seq_len)


            logger.info(f"series {i} ({sid}) | {series_df['date'].nunique()} steps x {series_df['cols'].nunique()} channel(s) | "


                        f"seasonal_period={seasonal_period} | split={self.train_ratio:.2f}/{self.val_ratio:.2f}/{self.test_ratio:.2f} | "


                        f"train={train_df['date'].nunique()} | val={val_df['date'].nunique()} | test input={test_df['date'].nunique()} steps", extra={"tag": "data-meta"})


            logger.info("training started", extra={"tag": "train"})

            # Setup sampling rate for efficient training
            if sampling_rate_train == 0:  # only calculate for the first series, then reuse the same rate for subsequent series to ensure consistency in training efficiency across series
                sampling_rate_train = calculate_sampling_rate_train(ts_len, 
                                                        self.dataset_config.get("dataset"), 
                                                        self.forecaster.pred_len, 
                                                        mode=self.eval_config.get("train_sampling_type",'preset3'),
                                                        override_rate=self.eval_config.get("sampling_rate_train", None))

            self.forecaster.sampling_rate = sampling_rate_train

            logger.debug(f"Tune training sampling rate to {sampling_rate_train} for efficient rolling training.")

            # Setup sampler for rolling training
            sampler_train = RollingSampler(mode=self.eval_config.get("sampling_mode", "even"),
                                           sampling_rate=sampling_rate_train)

            # --- 1. Train ---
            t0 = time.time()
            self.forecaster.fit(train_val_df, 
                                val_ratio=self.val_ratio, 
                                norm=False,
                                rolling_strategy=sampler_train)
            
            train_time = time.time() - t0

            logger.info(f"training done in {train_time:.2f}s | sampling_rate={sampling_rate_train}", extra={"tag": "train"})

            # --- 2. Validation Evaluation ---
            t1 = time.time()

            # Setup sampling rate for efficient evaluation
            if sampling_rate_test == 0:  # only calculate for the first series, then reuse the same rate for subsequent series to ensure consistency in evaluation efficiency across series
                sampling_rate_test = calculate_sampling_rate_test(ts_len, 
                                                        self.dataset_config.get("dataset"), 
                                                        self.forecaster.pred_len, 
                                                        mode=self.eval_config.get("test_sampling_type", "half-overlapping"),
                                                        override_rate=self.eval_config.get("sampling_rate_test", None))

            self.forecaster.sampling_rate = sampling_rate_test

            logger.info("validation started", extra={"tag": "test"})

            logger.debug(f"Tune validation sampling rate to {sampling_rate_test} for efficient rolling evaluation.")
            # Setup sampler for rolling evaluation
            sampler_test = RollingSampler(mode=self.eval_config.get("sampling_mode", "even"), 
                                          sampling_rate=sampling_rate_test)

            if str(self.model_family).lower() == "stats":
                y_val_pred, y_val_true = self.forecaster.rolling_predict(val_df, 
                                                                     rolling_strategy=sampler_test, 
                                                                     norm=False, 
                                                                     return_type="dataframe",
                                                                     rolling_start_index=split_val_idx
                                                                     )
            else:
                y_val_pred, y_val_true = self.forecaster.rolling_predict(val_df, 
                                                                        rolling_strategy=sampler_test, 
                                                                        norm=False, 
                                                                        return_type="dataframe",
                                                                        )
            val_time = time.time() - t1
            all_series_val_preds.append(y_val_pred)
            all_series_val_trues.append(y_val_true)

            logger.info(f"validation done in {val_time:.2f}s | sampling_rate={sampling_rate_test}", extra={"tag": "test"})


            logger.info("testing started", extra={"tag": "test"})

            logger.debug(f"Tune testing sampling rate to {sampling_rate_test} for efficient rolling evaluation.")

            # --- 3. Testing Evaluation ---
            t2 = time.time()
            if str(self.model_family).lower() == "stats":
                y_test_pred, y_test_true = self.forecaster.rolling_predict(test_df, 
                                                                     rolling_strategy=sampler_test, 
                                                                     norm=False, 
                                                                     return_type="dataframe",
                                                                     rolling_start_index=split_test_idx
                                                                     )
            else:
                y_test_pred, y_test_true = self.forecaster.rolling_predict(test_df, 
                                                                        rolling_strategy=sampler_test, 
                                                                        norm=False, 
                                                                        return_type="dataframe")
            test_time = time.time() - t2
            all_series_test_preds.append(y_test_pred)
            all_series_test_trues.append(y_test_true)

            logger.info(f"testing done in {test_time:.2f}s | sampling_rate={sampling_rate_test}", extra={"tag": "test"})


            # Helper to calculate metrics from dataframe outputs
            def _get_metrics_from_df(y_p, y_t):
                feat_cols = [c for c in y_p.columns if c not in ("id", "fct", "date")]
                preds_arr = np.stack([np.stack(y_p[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
                trues_arr = np.stack([np.stack(y_t[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
                mase_scale = self._align_mase_denominators(mase_denominators, feat_cols, sid)

                # Handle NaNs and infinite values in predictions to prevent metric calculation errors
                if not np.isfinite(preds_arr).all():
                    logger.warning("model produced NaN/Inf predictions", extra={"tag": "test"})
                    # replace NaN/Inf with large finite numbers to allow metric calculation to proceed
                    preds_arr = np.nan_to_num(preds_arr, nan=0.0, posinf=1e10, neginf=-1e10)

                rmsse_scale = (None if rmsse_denominators_ is None
                               else self._align_mase_denominators(rmsse_denominators_, feat_cols, sid))
                return self._point_metrics(trues_arr, preds_arr, mase_scale, rmsse_scale)

            # Calculate metrics for both sets
            val_metrics = _get_metrics_from_df(y_val_pred, y_val_true)
            test_metrics = _get_metrics_from_df(y_test_pred, y_test_true)

            # Aggregate per-series results
            file_result = {
                "file": str(sid),
                "train_time": float(train_time),
                "val_time": float(val_time),
                "test_time": float(test_time),
                "val_metrics": {k: float(v) for k, v in val_metrics.items() if v is not None},
                "test_metrics": {k: float(v) for k, v in test_metrics.items() if v is not None},
                "seasonal_period": int(seasonal_period),
                "n_zero_mase_denominators": int((mase_denominators == 0).sum()),
                # Add the split indices here
                "split_val_index": int(split_val_idx) if split_val_idx is not None else None,
                "split_test_index": int(split_test_idx) if split_test_idx is not None else None,
            }
            all_results["files_processed"].append(file_result["file"])
            all_results["total_train_time"] += train_time
            all_results["total_val_time"] += val_time
            all_results["total_test_time"] += test_time
            all_results['sampling_rate_train'] = sampling_rate_train
            all_results['sampling_rate_test'] = sampling_rate_test
            all_results["per_file_results"].append(file_result)

            # cleanup to free memory before next iteration
            if hasattr(self.forecaster, 'model') and self.forecaster.model is not None:
                del self.forecaster.model
                self.forecaster.model = None  
            
            gc.collect()
            _empty_cuda_cache()

        # Calculate average metrics across all series
        all_results["average_val_metrics"] = calculate_mean_metrics_list([x["val_metrics"] for x in all_results["per_file_results"]])
        all_results["average_test_metrics"] = calculate_mean_metrics_list([x["test_metrics"] for x in all_results["per_file_results"]])

        # Concatenate all series dataframes for final output
        final_val_pred_df = pd.concat(all_series_val_preds, axis=0).reset_index(drop=True)
        final_val_true_df = pd.concat(all_series_val_trues, axis=0).reset_index(drop=True)
        final_test_pred_df = pd.concat(all_series_test_preds, axis=0).reset_index(drop=True)
        final_test_true_df = pd.concat(all_series_test_trues, axis=0).reset_index(drop=True)

        sampling_rate_id = f"train{sampling_rate_train}_test{sampling_rate_test}"

        # Prepare output directory
        output_dir = os.path.join(output_dir, model_name, dataset_name, config_id, sampling_rate_id, str(seed))
        os.makedirs(output_dir, exist_ok=True)

        # save config info 
        config_save_dir = os.path.join(output_dir, "config_info")
        os.makedirs(config_save_dir, exist_ok=True)
        self.resolved_configs_bundle["eval_config"]["sampling_rate_train"] = sampling_rate_train # update eval config's sampling info to save 
        self.resolved_configs_bundle["eval_config"]["sampling_rate_test"] = sampling_rate_test # update eval config's sampling info to save
        with open(os.path.join(config_save_dir, "running_config.json"), "w") as f:
            json.dump(self.resolved_configs_bundle, f, indent=4)

        # Save both validation and test benchmark results
        save_benchmark_results(all_results, final_val_pred_df, final_val_true_df, output_dir, f"{dataset_name}_val", model_name)
        save_benchmark_results(all_results, final_test_pred_df, final_test_true_df, output_dir, f"{dataset_name}_test", model_name)

        # print("validation raw output: ", final_val_pred_df.head())
        # print("validation ground truth: ", final_val_true_df.head())
        
        # print("test raw output: ", final_test_pred_df.head())
        # print("test ground truth: ", final_test_true_df.head())

        return all_results if return_results else {}



@dataclass
class MultiSeriesPipeline:
    """
    Train-once single-series pipeline that accepts a FULL dataframe (multiple ids)
    and iterates internally over each id (series). Aggregates per-series results.

    Family-specific split policy:
      - DL:    split_time(..., seq_len=sequence_length)   # preserve context
      - stats: split_time(..., seq_len=None) -> also returns split_time_index

    Expected columns in `full_df`: ['id', 'date', 'y', (optional) 'cols', ...]
    """
    forecaster: Any           # returns a fresh forecaster per series
    dataset_config: Dict[str, Any]
    eval_config: Dict[str, Any]
    model_family: str = "dl"                        # "dl" | "stats"
    metrics: Optional[List[Metric]] = None
    backend: Any = None                             # reserved for future parallelization
    id_col: str = "id"
    date_col: str = "date"
    keep_predictions: bool = False                  # set True to store per-series y_pred/y_true

    def _infer_num_features(self, df: pd.DataFrame) -> int:
        return int(df["cols"].nunique()) if "cols" in df.columns else 1

    def _time_split_multi(
        self, df: pd.DataFrame, test_ratio: float, seq_len: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Dict[str, int]]]:
        
        id_col = getattr(self, "id_col", "id")
        is_stats = str(self.model_family).lower() == "stats"

        trains, tests = [], []
        split_idx_by_id: Dict[str, int] = {}

        for sid, g in df.groupby(id_col, sort=False):
            if is_stats:
                train_i, test_i, split_i = split_time(g, ratio=test_ratio, seq_len=None)
                split_idx_by_id[str(sid)] = int(split_i)
            else:
                train_i, test_i = split_time(g, ratio=test_ratio, seq_len=seq_len)
            trains.append(train_i)
            tests.append(test_i)

        train_val_df = pd.concat(trains, ignore_index=True) if trains else df.iloc[0:0]
        test_df      = pd.concat(tests,  ignore_index=True) if tests  else df.iloc[0:0]
        return train_val_df, test_df, (split_idx_by_id if is_stats else None)
        
    def _get_split_ratio(self) -> None:

        # initialize the train/val/test ratio
        self.train_ratio = float(self.eval_config.get("train_ratio", 0.6))
        self.val_ratio  = float(self.eval_config.get("val_ratio", 0.2))
        self.test_ratio = float(self.eval_config.get("test_ratio", 0.2))

        # update val ratio for train/val split
        if self.val_ratio < 1:
            self.val_ratio = self.val_ratio / (self.train_ratio + self.val_ratio)

        if self.test_ratio > 1:
            self.test_ratio = int(self.test_ratio)
            self.val_ratio = self.test_ratio
    
        return
    
    def _get_seq_len(self) -> None:

        # get sequence length
        if str(self.model_family).lower() == "stats":
            self.seq_len = None
        else:
            self.seq_len = int(self.dataset_config.get("sequence_length", 96))

    
    def run(
        self,
        full_df: pd.DataFrame,
        *,
        dataset_name: str,
        model_name: str,
        output_dir: Optional[str] = None,
        seed: Optional[int] = None,
        return_results: bool = True
    ) -> Dict[str, Any]:
        
        # initialize config and result dict
        num_features = self._infer_num_features(full_df)

        # save the raw forecaster
        self.forecaster_unfitted = copy.deepcopy(self.forecaster)

        # create result dict
        all_results: Dict[str, Any] = {
            "dataset": dataset_name,
            "model": model_name,
            "seed": seed,
            "files_processed": [],        # here: series ids
            "total_train_time": 0.0,
            "total_test_time": 0.0,
            "per_file_results": [],       # per-series dicts
            "num_features": int(num_features)
        }

        
        # reinitialize the forecaster 
        self.forecaster = copy.deepcopy(self.forecaster_unfitted)
        
        # load series data
        series_df = full_df.copy()

        # truncate ett to be consistent with literature
        if any("etth" in str(i).lower() for i in series_df["id"].unique()):
            series_df = series_df.sort_values(["date"]).groupby("id").head(100800)
            logger.info("Truncate the ETT data to be consistent with literature.", extra={"tag": "data-meta"})

        # check data matches the long format (id, date, cols, data)
        series_df, meta_info = check_tsb_data(series_df, id_col='id')

        
        # fetch train/val/test ratio and seq_len
        self._get_split_ratio()
        ts_len_list = meta_info['timesteps_per_id'].values()
        self._get_seq_len()

        # normalize the data (fit on train and transform entire series per id)
        normalizer = MultiSeriesNormalizer(scaler_type="standard") # pre-normalize for all methods
        series_df = normalizer.fit_transform(series_df, train_ratio=self.train_ratio)

        # split into train_val/test df across all ids
        train_val_df, test_df, split_idx = self._time_split_multi(series_df,
                                                                  self.test_ratio, 
                                                                  self.seq_len)

        logger.info(f"split rows: train+val={len(train_val_df)} | test={len(test_df)}", extra={"tag": "data-meta"})

        # prepare sampling evaluation strategy (#BUG need to change later for sampling rate calculation)
        sampling_rate = calculate_sampling_rate(max(ts_len_list), 
                                                self.dataset_config.get("dataset"))

        self.forecaster.sampling_rate = sampling_rate # overwrite

        logger.debug(f"Tune sampling rate to {sampling_rate}")

        sampler = RollingSampler(mode="even", 
                                 sampling_rate=sampling_rate)

        # train
        t0 = time.time()
        self.forecaster.fit(train_val_df, 
                            val_ratio=self.val_ratio,
                            norm=False)
        train_time = time.time() - t0

        logger.info("training done on all series", extra={"tag": "train"})

        # predict

        t1 = time.time()
        y_pred, y_true = self.forecaster.rolling_predict(test_df,
                                                    rolling_strategy=sampler,
                                                    norm=False,
                                                    return_type="dataframe")  # array or dataframe
        
        test_time = time.time() - t1
        
        logger.info(f"inference done on all series | y_pred {y_pred.shape}", extra={"tag": "test"})

        # calculate metrics from dataframe result
        # feature columns (exclude id and fct) and reconstruct arrays: (N, H, C)

        series_ids = y_pred[self.id_col].drop_duplicates().tolist()
        assert sorted(series_ids) == sorted(test_df[self.id_col].drop_duplicates().tolist())

        preds_arr_list = []
        trues_arr_list = []

        # evaluate per series
        for i, sid in enumerate(series_ids):
            
            logger.info(f"evaluate series {sid}", extra={"tag": "test"})
            y_pred_i, y_true_i = y_pred[y_pred['id'] == sid], y_true[y_true['id'] == sid]

            feat_cols = [c for c in y_pred_i.columns if c not in ("id", "fct", "date")]
            preds_arr = np.stack([np.stack(y_pred_i[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)
            trues_arr = np.stack([np.stack(y_true_i[c].to_numpy()) for c in feat_cols], axis=-1).astype(np.float32)

            preds_arr_list.append(preds_arr)
            trues_arr_list.append(trues_arr)

            metrics = evaluate_model(trues_arr, preds_arr)

            # Convert numpy values to Python native types for JSON serialization
            metrics_dict = {k: float(v) for k, v in metrics.items()}

            # get results
            file_result: Dict[str, Any] = {
                "file": str(sid),  # keep the same key name as your example loop
                "train_time": float(train_time),
                "test_time": float(test_time),
                "metrics": metrics_dict,
            }
            
            if split_idx is not None:
                file_result["split_time_index"] = int(split_idx)
            if self.keep_predictions:
                # convert (Series/arrays) to lists for JSON safety
                file_result["y_true"] = np.asarray(y_true).tolist()
                file_result["y_pred"] = np.asarray(y_pred).tolist()

            # append and aggregate
            all_results["files_processed"].append(file_result["file"])
            all_results["total_train_time"] += file_result["train_time"]
            all_results["total_test_time"] += file_result["test_time"]
            all_results["per_file_results"].append(file_result)

        # average metrics across series
        all_results["average_metrics"] = calculate_average_metrics(all_results["per_file_results"])

        output_dir = os.path.join(output_dir, model_name, str(seed))

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Save results
        save_results(all_results, output_dir, dataset_name, model_name)

        return all_results if return_results else {}



def make_pipeline_simple(
    *,
    pipeline_type: Optional[str],
    forecaster: Any,
    dataset_config: Dict[str, Any],
    eval_config: Dict[str, Any],
    model_family: str = "dl",
    metrics: Optional[List[Metric]] = None,
    eval_target: str = "test",
    resolved_configs_bundle: Optional[Dict[str, Any]] = None
) -> MultiSeriesPipeline:
    """Factory returning the multi-series pipeline; passes model_family through."""
    _ = pipeline_type
    
    if pipeline_type.lower() == 'single':

        return SingleSeriesPipeline(
            forecaster=forecaster,
            dataset_config=dataset_config,
            eval_config=eval_config,
            model_family=model_family,
            metrics=metrics,
            eval_target=eval_target,
            resolved_configs_bundle=resolved_configs_bundle
        )
    
    elif pipeline_type.lower() == 'multi':

        return MultiSeriesPipeline(
            forecaster=forecaster,
            dataset_config=dataset_config,
            eval_config=eval_config,
            model_family=model_family,
            metrics=metrics,
        )
