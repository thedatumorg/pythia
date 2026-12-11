import torch
import pandas as pd
import numpy as np

from ...utils.frame import long_to_wide
from .deeplearning_base import FoundationModelForecaster
from ..base import register
from ...models.timesfm.v1.src.timesfm.timesfm_torch import TimesFmTorch
from ...models.timesfm.v1.src.timesfm import timesfm_base
import logging

logger = logging.getLogger(__name__)


@register("timesfm_v1")
class TimesFMV1Forecaster(FoundationModelForecaster):
    """
    TimesFM 1.0 — Google's decoder-only time-series foundation model (zero-shot).

    Overview:
        A patch-based decoder-only Transformer pretrained on a large time-series corpus. Weights are
        loaded from ``google/timesfm-1.0-200m-pytorch`` (or ``checkpoint_path``/``local_dir``).

    Parameters
    ----------
    num_features : int, optional
        Number of channels per series.
    seq_len : int, default=96
        Length of the input (look-back) window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Length of the decoder start-token segment; unused by models without a decoder.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - fcst_type ["point"]
        - batch_size [16]
        - backend [derived]
        - input_patch_len [32]
        - horizon_len [derived]
        - output_patch_len [128]
        - num_layers [20]
        - num_heads [16]
        - model_dims [1280]
        - use_positional_embedding [True]
        - checkpoint_path [None]
        - local_dir [None]
    dataset_config : dict, optional
        Dataset information, e.g. ``frequency`` (pandas offset alias used for the
        seasonal period and future timestamps). ``None`` is treated as ``{}``.
    inverse : bool, default=False
        Whether to inverse-transform normalised outputs back to the original scale.
    sampling : str, default="none"
        Sampling strategy for training windows.
    sampling_rate : float, default=1.0
        Fraction of training windows kept when a sampling strategy is used.
    verbose : bool, default=True
        Whether to log training and evaluation progress.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    _tags = {"python_dependencies": ["huggingface-hub"], "capability:probabilistic": True}

    def __init__(
        self,
        num_features,
        seq_len=96,
        pred_len=96,
        label_len=0,
        device=None,
        model_config=None,
        dataset_config=None,
        inverse=False,
        sampling="none",
        sampling_rate=1.0,
        verbose=True,
        random_state=42,
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = 0
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.model_config = model_config
        self.dataset_config = dataset_config if dataset_config is not None else {}
        self.num_features = num_features

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "timesfm_v1",
            "repo_id": "google/timesfm-1.0-200m-pytorch",
            "local_dir": None,
            "checkpoint_path": None,
            "num_layers": 20,
            "num_heads": 16,
            "model_dims": 1280,
            "input_patch_len": 32,
            "output_patch_len": 128,
            "context_len": max(seq_len, 512),
            "horizon_len": pred_len,
            "backend": "gpu" if torch.cuda.is_available() else "cpu",
            "per_core_batch_size": 16,
            "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "use_positional_embedding": True,
            "fcst_type": "point",
            "batch_size": 16,
        }, model_config)

        self.freq = self.dataset_config.setdefault("frequency", "t")
        self.fcst_type = self.model_config.setdefault("fcst_type", "point")
        self.batch_size = self.model_config.setdefault("batch_size", 16)

        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None
        self.model = None

        if self.verbose:
            model_name = self.model_config.get("model", "TimesFMV1")
            logger.debug(f"Initializing {model_name} forecaster")
            logger.debug(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")

    def _round_up_to_multiple(self, x, base):
        return ((x + base - 1) // base) * base

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """TimesFM v1 wrapper is zero-shot only."""
        pass

    def _map_freq_to_timesfm(self, freq_str):
        """
        TimesFM v1 expects: 0 = high frequency; 1 = medium frequency; 2 = low frequency
        """
        if freq_str is None:
            return 0

        freq_str = str(freq_str).lower()

        high_freq = {"t", "min", "minute", "5min", "15min", "30min", "h", "hour"}
        med_freq = {"d", "day", "b", "businessday", "w", "week"}
        low_freq = {"m", "month", "q", "quarter", "y", "year", "a"}

        if freq_str in high_freq:
            return 0
        elif freq_str in med_freq:
            return 1
        elif freq_str in low_freq:
            return 2
        else:
            return 0

    def _initialize_model(self):
        """Initialize TimesFM v1 pretrained model."""

        backend = self.model_config.get(
            "backend",
            "gpu" if torch.cuda.is_available() else "cpu"
        )
        
        # NOTE: round up context length to nearest multiple of patch_len
        patch_len = self.model_config.get("input_patch_len", 32)
        timesfm_context_len = self._round_up_to_multiple(self.seq_len, patch_len)
        if self.verbose:
            logger.debug(f"Original context length: {self.seq_len}, Rounded context length: {timesfm_context_len}")
        self.timesfm_context_len = timesfm_context_len

        hparams = timesfm_base.TimesFmHparams(
            backend=backend,
            per_core_batch_size=self.batch_size,
            horizon_len=max(self.pred_len, self.model_config.get("horizon_len", self.pred_len)),
            context_len=timesfm_context_len,
            input_patch_len=self.model_config.get("input_patch_len", 32),
            output_patch_len=self.model_config.get("output_patch_len", 128),
            num_layers=self.model_config.get("num_layers", 20),
            num_heads=self.model_config.get("num_heads", 16),
            model_dims=self.model_config.get("model_dims", 1280),
            quantiles=self.model_config.get(
                "quantiles", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            ),
            use_positional_embedding=self.model_config.get("use_positional_embedding", True),
        )

        checkpoint = timesfm_base.TimesFmCheckpoint(
            huggingface_repo_id=self.model_config.get(
                "repo_id", "google/timesfm-1.0-200m-pytorch"
            ),
            path=self.model_config.get("checkpoint_path", None),
            local_dir=self.model_config.get("local_dir", None),
        )
        model = TimesFmTorch(hparams=hparams, checkpoint=checkpoint)
        model.load_from_checkpoint(checkpoint)
        self.model = model
        self._timesfm_freq = self._map_freq_to_timesfm(self.freq)

    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        """Zero-shot forecasting only."""
        self._initialize_model()
        logger.debug("Initialize TimesFM v1 model for Zero-shot forecasting.")
        return self

    def _build_batch_for_timesfm(self, batch_x):
        """
        Convert batch_x from (B, L, C) to list[np.ndarray] of length B*C,
        each entry shape (L,).
        """
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.contiguous().permute(0, 2, 1)  # (B, C, L)
        inputs_batch = batch_x.reshape(batch_size * n_channels, seq_len)
        inputs_batch = inputs_batch.detach().cpu().numpy()
        return [inputs_batch[i] for i in range(inputs_batch.shape[0])]

    def _make_prediction(self, batch_x, with_quantiles=False):
        """Make prediction for a single batch."""
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x_input = self._build_batch_for_timesfm(batch_x)
        freq_list = [self._timesfm_freq] * len(batch_x_input)

        point_forecast, quantile_forecast = self.model._forecast(
            inputs=batch_x_input,
            freq=freq_list,
            forecast_context_len=self.seq_len,
            return_forecast_on_context=False,
        )

        if self.fcst_type in ["point", "mean"]:
            output = point_forecast.reshape(batch_size, n_channels, self.pred_len)
            output = np.transpose(output, (0, 2, 1))  # (B, H, C)
        elif self.fcst_type in ["prob", "probalistic", "probabilistic"]:
            output = quantile_forecast.reshape(
                batch_size, n_channels, self.pred_len, -1
            )
            output = np.transpose(output, (0, 2, 1, 3))  # (B, H, C, Q)
        else:
            raise ValueError(f"Unsupported fcst_type: {self.fcst_type}")
        if not with_quantiles:
            return output
        # quantile head layout: [mean, q0.1, ..., q0.9]
        deciles = np.asarray(quantile_forecast)[..., 1:10].reshape(batch_size, n_channels, self.pred_len, 9)
        deciles = np.transpose(deciles, (0, 2, 1, 3))  # (B, H, C, 9)
        return output, self._quantiles_from_grid(deciles, np.arange(1, 10) / 10.0)

    def predict(self, context_df, return_type="dataframe"):
        """One-step prediction across IDs. No rolling."""
        test_loader = self._prepare_test_data(context_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
            f"X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
            f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        preds = []
        trues = []
        q_preds = []

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)

                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting {i} batch, shape of {batch_x.shape}---")

                if self.quantiles:
                    outputs, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_preds.append(self._inverse_quantiles(np.asarray(q_out)[:, -self.pred_len:]))
                else:
                    outputs = self._make_prediction(batch_x)

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(
                            outputs,
                            [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])]
                        )
                    outputs = self.scaler.inverse_transform(
                        outputs.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)
                    batch_y = self.scaler.inverse_transform(
                        batch_y.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        q_arr = np.concatenate(q_preds, axis=0).astype(np.float32) if self.quantiles else None
        return_type = return_type.lower()
        if return_type == "array":
            return (preds.astype(np.float32), q_arr) if self.quantiles else preds.astype(np.float32)

        elif return_type == "dataframe":
            future_df_pred = self.future_df_all.copy()
            future_df_pred["data"] = preds.flatten()
            future_df_pred = long_to_wide(future_df_pred)
            if self.quantiles:
                future_df_pred = self._with_quantile_columns(future_df_pred, self.future_df_all, q_arr)
            return future_df_pred

        else:
            raise ValueError("return_type must be 'array' or 'dataframe'")

    def rolling_predict(
        self,
        data_df,
        rolling_strategy=None,
        norm=False,
        return_type="array",
    ):
        """Multi-step prediction across IDs. Rolling."""

        self.rolling_strategy = rolling_strategy
        self.norm = norm

        test_loader = self._prepare_test_data_rolling(data_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
            f"X_mark_test: {self.X_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
            f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        preds = []
        trues = []
        q_preds = []

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark = batch_x_mark.to(self.device)
                batch_y_mark = batch_y_mark.to(self.device)

                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting {i} batch, shape of {batch_x.shape}---")

                if self.quantiles:
                    outputs, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_preds.append(self._inverse_quantiles(np.asarray(q_out)[:, -self.pred_len:]))
                else:
                    outputs = self._make_prediction(batch_x)

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(
                            outputs,
                            [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])]
                        )
                    outputs = self.scaler.inverse_transform(
                        outputs.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)
                    batch_y = self.scaler.inverse_transform(
                        batch_y.reshape(shape[0] * shape[1], -1)
                    ).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        if self.verbose and preds.size > 0:
            logger.debug(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")

        if self.quantiles:
            # kept for every return_type, so dataframe callers (the benchmark pipeline) can read it
            self.last_quantile_preds_ = np.concatenate(q_preds, axis=0).astype(np.float32)
        if return_type == "array":
            if self.quantiles:
                return preds.astype(np.float32), trues.astype(np.float32), self.last_quantile_preds_
            return preds.astype(np.float32), trues.astype(np.float32)

        elif return_type == "dataframe":
            N, H, C = preds.shape
            if getattr(self, "feat_col_name", None) is None:
                self.feat_col_name = [f"f{c}" for c in range(C)]

            P = np.transpose(preds, (0, 2, 1))  # (N, C, H)
            T = np.transpose(trues, (0, 2, 1))  # (N, C, H)

            pred_data = {
                "id": self.window_ids_test,
                "fct": pd.to_datetime(self.fcts_test),
            }
            true_data = {
                "id": self.window_ids_test,
                "fct": pd.to_datetime(self.fcts_test),
            }

            for j, name in enumerate(self.feat_col_name):
                pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
                true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

            pred_df = pd.DataFrame(pred_data)
            true_df = pd.DataFrame(true_data)

            return pred_df, true_df

        else:
            raise ValueError("return_type must be 'array' or 'dataframe'")
