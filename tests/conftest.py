"""Shared fixtures for the pythia test-suite.

Forecasters are fitted on tiny synthetic data with the package's default model
configs (pythia/forecasting/configs/model_config.json), shortened to one training
epoch, and cached per (model, data kind) so each model is fitted once per session.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pythia.forecasting as pf
from pythia.forecasting.forecaster.base import _canon

H = 8          # forecast horizon
SEQ_LEN = 24   # look-back window
N_STEPS = 160  # length of the synthetic series
SEED = 2025

# models taking > 60 s on AirPassengers in the regression baseline
SLOW_MODELS = {"bats", "tbats"}

_CONFIG_PATH = Path(pf.__file__).parent / "configs" / "model_config.json"


def pytest_addoption(parser):
    parser.addoption("--run-fm", action="store_true", help="also test foundation models (downloads weights)")
    parser.addoption("--run-slow", action="store_true", help="also test slow models")


def pytest_configure(config):
    config.addinivalue_line("markers", "fm: foundation model (downloads pretrained weights)")
    config.addinivalue_line("markers", "slow: slow to fit")


def pytest_collection_modifyitems(config, items):
    skip_fm = pytest.mark.skip(reason="foundation model: use --run-fm")
    skip_slow = pytest.mark.skip(reason="slow model: use --run-slow")
    for item in items:
        if "fm" in item.keywords and not config.getoption("--run-fm"):
            item.add_marker(skip_fm)
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------
def _dates(n):
    return pd.date_range("2020-01-01", periods=n, freq="D")


def make_uts(n=N_STEPS):
    """Single-channel long-format series: trend + weekly seasonality + noise."""
    rng = np.random.default_rng(0)
    t = np.arange(n)
    y = 50 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.5, n)
    return pd.DataFrame({"id": "A", "date": _dates(n), "cols": "y", "data": y})


# channels deliberately listed out of alphabetical order, with well-separated scales,
# so a channel mix-up in the output is detectable
MTS_LEVELS = {"z": 1000.0, "a": 0.0, "m": 50.0}


def make_mts(n=N_STEPS):
    rng = np.random.default_rng(1)
    t = np.arange(n)
    rows = []
    for i, d in enumerate(_dates(n)):
        for c, level in MTS_LEVELS.items():
            rows.append({"id": "A", "date": d, "cols": c,
                         "data": level + 3 * np.sin(2 * np.pi * t[i] / 7 + len(c)) + rng.normal(0, 0.1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# model construction
# ---------------------------------------------------------------------------
def _load_default_configs():
    by_name = {}
    for cfg in json.load(open(_CONFIG_PATH)):
        for name in [cfg.get("model", "")] + list(cfg.get("aliases", [])):
            by_name.setdefault(_canon(name), cfg)
    return by_name


_DEFAULT_CONFIGS = _load_default_configs()


def default_model_config(name):
    cfg = dict(_DEFAULT_CONFIGS.get(_canon(name), {"model": name}))
    cfg = {k: (v["__grid__"][0] if isinstance(v, dict) and "__grid__" in v else v) for k, v in cfg.items()}
    for k in ("num_epochs", "train_epochs", "epochs"):
        if k in cfg:
            cfg[k] = 1
    if "patience" in cfg:
        cfg["patience"] = 1
    return cfg


def _device():
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build(name, num_features):
    cls = pf.get_model_cls(name)
    # label_len exactly as the benchmark pipeline derives it (run_pipeline.py): a ratio in
    # (0, 1] of the look-back, default 0.5; any other value becomes 0
    label_len = default_model_config(name).get("label_len", 0.5)
    label_len = int(SEQ_LEN * label_len) if 0 < label_len <= 1 else 0
    kwargs = dict(seq_len=SEQ_LEN, pred_len=H, label_len=label_len, num_features=num_features,
                  model_config=default_model_config(name), dataset_config={"dataset": "synthetic", "frequency": "D"},
                  inverse=True)
    if cls.get_class_tag("requires_torch"):
        kwargs["device"] = _device()
    return pf.create_forecaster(name, **kwargs)


def missing_dependencies(name):
    """pip packages declared in the model's python_dependencies tag that are not importable."""
    return pf.missing_dependencies(name)


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# fitted-model cache (fit each model once per data kind, in a scratch cwd)
# ---------------------------------------------------------------------------
class FitResult:
    def __init__(self):
        self.model = None
        self.error = None
        self.predict_df = None
        self.predict_arr = None
        self.rolling_last = None
        self.files_written = []


_CACHE = {}


def fitted(name, kind, tmp_root):
    """Fit ``name`` on ``kind`` ('uts' or 'mts') data, predict, and record side effects."""
    key = (name, kind)
    if key in _CACHE:
        return _CACHE[key]
    res = FitResult()
    df = make_uts() if kind == "uts" else make_mts()
    n_ch = df["cols"].nunique()
    cutoff = df["date"].drop_duplicates().iloc[-H]
    train = df[df["date"] < cutoff]
    workdir = tmp_root / f"{name}-{kind}"
    workdir.mkdir(parents=True, exist_ok=True)
    old_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        seed_everything()
        res.model = build(name, n_ch)
        res.model.fit(data_df=train)
        res.predict_df = res.model.predict(context_df=train, return_type="dataframe")
        res.predict_arr = np.asarray(res.model.predict(context_df=train, return_type="array"), dtype=float)
        preds, _ = res.model.rolling_predict(df, return_type="array")
        res.rolling_last = np.asarray(preds, dtype=float)[-1]
    except Exception as e:  # recorded; the tests decide whether this is expected
        res.error = e
    finally:
        os.chdir(old_cwd)
        res.files_written = sorted(str(p.relative_to(workdir)) for p in workdir.rglob("*"))
    _CACHE[key] = res
    return res


@pytest.fixture(scope="session")
def fit_root(tmp_path_factory):
    return tmp_path_factory.mktemp("fits")
