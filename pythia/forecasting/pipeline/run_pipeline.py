import os
import json
import random
import traceback
import numpy as np
import pandas as pd

from datetime import datetime

from pathlib import Path
from typing import Any, Dict

from ..data.data_utils import (
    load_config,
    find_dataset_config,
    find_model_config,
    parse_params_to_dict,
    apply_overrides,
    get_csv_files,
    load_and_concat_csv
)

from .pipeline_strategy import make_pipeline_simple

from ..backends.sequential import SequentialBackend
from ..forecaster.factory import create_forecaster, get_model_family
import logging

logger = logging.getLogger(__name__)

def _count_parameters(forecaster):
    """Number of trainable parameters of a torch-based forecaster, else None."""
    model = getattr(forecaster, "model", None)
    params = getattr(model, "parameters", None)
    if not callable(params):
        return None
    try:
        return sum(p.numel() for p in params())
    except Exception:
        return None


def _set_seed(seed: int):
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch
    except ImportError:  # statistical / ML models only
        return
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def run_forecasting(
    dataset_name: str,
    model_name: str,
    dataset_path: str | None,
    output_dir: str,
    *,
    dataset_overrides: Dict[str, Any],
    model_overrides: Dict[str, Any],
    eval_overrides: Dict[str, Any],
    ERROR_PATH: str,
    EVAL_TYPE: str,
    SEED: int,
    CUDA_DEVICE: str,
    NUM_THREAD: int,
    CONFIG_DIR: str,     
    PIPELINE_STRATEGY: str,
    EVAL_TARGET: str = "test",      
    CONFIG_ID: str = "default"
):
    """
    Running evaluation for forecasting models.
    """

    _set_seed(SEED)
    #### load configs ####
    config_dir = Path(CONFIG_DIR)
    dataset_cfg_path = config_dir / "dataset_config.json"
    model_cfg_path   = config_dir / "model_config.json"
    eval_cfg_path    = config_dir / "eval_config.json"

    dataset_configs = load_config(dataset_cfg_path)
    model_configs   = load_config(model_cfg_path)
    eval_config     = load_config(eval_cfg_path)

    dataset_config = find_dataset_config(dataset_name, dataset_configs)
    model_config   = find_model_config(model_name, model_configs)

    dataset_config = apply_overrides(dataset_config, dataset_overrides)
    model_config   = apply_overrides(model_config,   model_overrides)
    eval_config    = apply_overrides(eval_config,    eval_overrides)

    logger.debug("resolved dataset config:\n" + json.dumps(dataset_config, indent=2))
    logger.debug("resolved model config:\n" + json.dumps(model_config, indent=2))
    logger.debug("resolved eval config:\n" + json.dumps(eval_config, indent=2))

    try:

        #### load data ####
        data_path = dataset_config.get('path')
        if dataset_path:   # CLI override for base folder
            # keep original leaf (if any) but point to new base dir
            if data_path:
                base_name = os.path.basename(data_path.rstrip("/"))
                data_path = os.path.join(dataset_path, base_name)
            else:
                data_path = dataset_path
            dataset_config['path'] = data_path

        if not data_path:
            raise ValueError("Dataset path is empty after overrides.")
        
        if "test_ratio" in dataset_config.keys():
            val_ratio = test_ratio = dataset_config["test_ratio"]
            eval_config["val_ratio"] = val_ratio
            eval_config["test_ratio"] = test_ratio
        

        csv_files = get_csv_files(data_path)
        
        logger.debug(f"source: {len(csv_files)} CSV file(s) under {data_path}")
        max_series_per_dataset = eval_config.get("max_series_per_dataset", len(csv_files))
        for i, p in enumerate(csv_files[:max_series_per_dataset]):  # preview up to max_series_per_dataset
            if logger.isEnabledFor(logging.DEBUG):  # avoid reading every file twice
                logger.debug(f"{p}: shape {pd.read_csv(p).shape}")

        full_df = load_and_concat_csv(csv_files[:max_series_per_dataset])
        n_ids, n_rows = full_df["id"].nunique(), len(full_df)
        num_features = full_df['cols'].nunique()

        # sequence/label/prediction length
        seq_len  = dataset_config.get("sequence_length", 24)
        pred_len = int(dataset_config.get("horizon", 24))
        label_len = model_config.get("label_len", 0.5)

        # handle seq_len ratio (if between 0 and 5, interpret as ratio of pred_len)
        if seq_len <= 5 and seq_len > 0:
            seq_len_ratio = seq_len
            seq_len = int(pred_len * seq_len_ratio)
            dataset_config["sequence_length"] = seq_len  # update for downstream use
            logger.debug(f"seq_len={seq_len} ({seq_len_ratio} x pred_len {pred_len})")
        seq_len = int(seq_len)  # ensure it's an integer
        if seq_len < pred_len:
            raise ValueError(f"Sequence length {seq_len} is too short relative to prediction length {pred_len}.")
        
        

        if label_len <= 1 and label_len > 0:
            label_len = int(seq_len * label_len)
        else:
            label_len = 0

        # 6) backend + forecaster
        backend = SequentialBackend()
        
        # count features per id (fix BUG: previously only count the unique value in 'cols', while series' features may differ)
        feat_counts = full_df.groupby("id")["cols"].nunique()

        # make sure all ids have the same number
        if PIPELINE_STRATEGY == "multi":
            assert feat_counts.nunique() == 1, \
                f"Inconsistent number of features per id: {feat_counts.to_dict()}"

        # global number of features
        num_features = int(feat_counts.iloc[0])

        # set up evaluation type (rolling or non-rolling)
        if EVAL_TYPE.lower() in ["non-rolling", "non_rolling"]:
            eval_config["test_ratio"] = dataset_config.get("horizon", 6)
        
        model_kwargs = {
            "seq_len": seq_len,
            "label_len": label_len,
            "pred_len": pred_len,
            "num_features": num_features,
            "device": model_config.get("device", None),
            "inverse": bool(model_config.get("inverse", False)),
            "model_config": model_config,
            "dataset_config": dataset_config,
        }
        # probabilistic evaluation (off by default): --eval-param quantiles=0.1,0.5,0.9
        quantiles = eval_config.get("quantiles")
        if quantiles:
            if isinstance(quantiles, str):
                quantiles = [float(x) for x in quantiles.strip("[]() ").replace(";", ",").split(",") if x.strip()]
            elif isinstance(quantiles, (int, float)):
                quantiles = [float(quantiles)]
            model_kwargs["quantiles"] = [float(x) for x in quantiles]
        model_kwargs["model_config"].update({k: v for k, v in model_overrides.items()
                                            if k not in {"seq_len","pred_len","label_len"}})
        
        # create_forecaster
        forecaster = create_forecaster(model_config["model"], **model_kwargs)

        model_family = get_model_family(model_config["model"])
        # one consolidated line per configuration category
        hp = ", ".join(f"{k}={v}" for k, v in model_config.items()
                       if k not in ("model", "aliases", "family", "wrapper_function_name"))
        n_params = _count_parameters(forecaster)
        logger.info(f"{dataset_config.get('dataset')} | source={data_path} ({len(csv_files)} CSV) | "
                    f"horizon={pred_len} | seq_len={seq_len} | label_len={label_len} | "
                    f"freq={dataset_config.get('frequency')}", extra={"tag": "data-config"})
        logger.info(f"{type(forecaster).__name__} ({model_family}) | device={getattr(forecaster, 'device', None)}"
                    + (f" | params={n_params:,}" if n_params else "") + (f" | {hp}" if hp else ""),
                    extra={"tag": "model-config"})
        logger.info(f"eval_target={EVAL_TARGET} | train/val/test={eval_config.get('train_ratio')}/"
                    f"{eval_config.get('val_ratio')}/{eval_config.get('test_ratio')} | "
                    f"sampling={eval_config.get('train_sampling_type')} | seed={SEED}", extra={"tag": "eval-config"})

        # ==========================================
        # GET RESOLVED CONFIGS FOR SAVING LATER
        # ==========================================

        resolved_configs_bundle = {
            "dataset_config": dataset_config,
            "model_config": model_config,
            "eval_config": eval_config,
            "metadata": {
                "pipeline_strategy": PIPELINE_STRATEGY,
                "eval_target": EVAL_TARGET,
                "seed": SEED,
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        }

        # with open(os.path.join(config_save_dir, "running_config.json"), "w") as f:
        #     json.dump(resolved_configs_bundle, f, indent=4)

        pipe = make_pipeline_simple(
            pipeline_type=PIPELINE_STRATEGY,
            forecaster=forecaster,
            dataset_config=dataset_config,   # <-- dataset-only
            eval_config=eval_config,         # <-- eval-only
            model_family=model_family,
            metrics=None,              # or None to use defaults
            eval_target=EVAL_TARGET,
            resolved_configs_bundle=resolved_configs_bundle
        )

        results = pipe.run(
            full_df,
            dataset_name=dataset_name,
            model_name=model_name,
            output_dir=output_dir,
            seed=SEED,
            config_id=CONFIG_ID
        )

    except Exception as e:
        logger.error(f"Error processing dataset: {dataset_name}, model {model_name}")
        traceback.print_exc()

        if ERROR_PATH is None or not ERROR_PATH.endswith("csv"):

            ERROR_PATH = "./error_log/error_bug.csv"

        ERROR_dir = os.path.dirname(ERROR_PATH)
        os.makedirs(ERROR_dir, exist_ok=True)
        
        error_details = {
                "dataset": dataset_name,
                "model": model_name,
                "hyperparams": model_config,
                "exception": str(e) + "trace: " + str(traceback.extract_tb(e.__traceback__)),
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        error_df = pd.DataFrame([error_details])
        # Check whether the file exists
        write_header = not os.path.exists(ERROR_PATH)
        error_df.to_csv(ERROR_PATH, mode='a', header=write_header, index=False)  
        logger.info(traceback.extract_tb(e.__traceback__))



    

    