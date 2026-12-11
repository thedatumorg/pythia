import torch
import pandas as pd
import numpy as np

from ...models.chronos.base import BaseChronosPipeline
from ...utils.frame import long_to_wide
from .deeplearning_base import FoundationModelForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)


@register("chronos_t5")
class ChronosT5Forecaster(FoundationModelForecaster):
    """
    Chronos-T5 — pretrained language-model-style forecasting foundation model (zero-shot).

    Overview:
        Chronos scales and quantises series values into tokens and models them with a T5 architecture;
        forecasts are obtained by sampling future tokens (``num_samples``, ``temperature``, ``top_k``,
        ``top_p``). Pretrained weights are loaded from Hugging Face (default ``amazon/chronos-t5-base``).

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
        - freq
        - fcst_type ["point"]
        - batch_size [16]
        - quantile_levels [[0.5]]
        - model_name ["Chronos-T5"]
        - max_batch_size [64]
        - num_samples [20]
        - temperature [1.0]
        - top_k [50]
        - top_p [1.0]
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

    _tags = {"python_dependencies": ["einops", "transformers"], "capability:probabilistic": True}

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
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.model_config = model_config or {}
        self.dataset_config = dataset_config or {}
        self.num_features = num_features

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "chronos_t5",
            "pretrained_path": "amazon/chronos-t5-base",
            "fcst_type": "point",
            "quantile_levels": [0.5],
            "batch_size": 1,
            "num_samples": 20,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 1.0,
        }, model_config)

        self.freq = self.dataset_config.setdefault("frequency", "t")
        self.model_config["freq"] = self.freq
        self.fcst_type = self.model_config.setdefault("fcst_type", "point")
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.quantile_levels = self.model_config.setdefault("quantile_levels", [0.5])

        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None
        self.model = None

        if self.verbose:
            model_name = self.model_config.get("model_name", "Chronos-T5")
            logger.debug(f"Initializing {model_name} forecaster")
            logger.debug(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        pass

    def _initialize_model(self):
        pretrained_path = self.model_config.setdefault(
            "pretrained_path", "amazon/chronos-t5-base"
        )

        model = BaseChronosPipeline.from_pretrained(
            pretrained_path,
            device_map="cuda" if self.device.type == "cuda" else "cpu",
        )

        if self.device.type == "cuda" and hasattr(model, "tokenizer"):
            if hasattr(model.tokenizer, "centers"):
                model.tokenizer.centers = model.tokenizer.centers.to(self.device)
            if hasattr(model.tokenizer, "boundaries"):
                model.tokenizer.boundaries = model.tokenizer.boundaries.to(self.device)
        self.model = model
        return model

    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        self._initialize_model()
        logger.debug("Initialized Chronos-T5 model for zero-shot forecasting.")
        return self

    def _build_batch_for_chronos_t5(self, batch_x):
        """
        Convert batch_x from shape (B, L, C) to Chronos-T5 input shape (B*C, L).
        """
        batch_size, seq_len, n_channels = batch_x.shape

        # (B, L, C) -> (B, C, L) -> (B*C, L)
        batch_x = batch_x.permute(0, 2, 1).contiguous()
        batch_x_flatten = batch_x.reshape(batch_size * n_channels, seq_len)

        meta = {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "n_channels": n_channels,
        }

        return batch_x_flatten, meta

    def _restore_point_output_shape(self, mean, meta):
        """
        mean: (B*C, H) -> (B, H, C)
        """
        B = meta["batch_size"]
        C = meta["n_channels"]
        return mean.reshape(B, C, self.pred_len).permute(0, 2, 1).contiguous()

    def _restore_quantile_output_shape(self, quantiles, meta):
        """
        quantiles: (B*C, H, Q) -> (B, H, C, Q)
        """
        B = meta["batch_size"]
        C = meta["n_channels"]
        Q = quantiles.shape[-1]
        return quantiles.reshape(B, C, self.pred_len, Q).permute(0, 2, 1, 3).contiguous()

    def _make_prediction(self, batch_x, with_quantiles=False):
        """
        Input batch_x shape: (B, L, C)
        """
        batch_x_input, meta = self._build_batch_for_chronos_t5(batch_x)
        max_chronos_batch = self.model_config.get("max_batch_size", 64)
        total_series = batch_x_input.shape[0]

        all_quantiles = []
        all_means = []

        if self.verbose:
            logger.debug(f"Chronos flattened batch: {total_series} series | "
                f"max_chronos_batch: {max_chronos_batch}")

        for start in range(0, total_series, max_chronos_batch):
            end = min(start + max_chronos_batch, total_series)

            chunk = batch_x_input[start:end].to(self.device)

            # if self.verbose:
            #     print(f"[🔥🔥🔥 debug] Chronos chunk: [{start}:{end}] shape={chunk.shape}")

            quantiles, mean = self.model.predict_quantiles(
                chunk,
                prediction_length=self.pred_len,
                quantile_levels=self._model_quantile_levels(),
                num_samples=self.model_config.get("num_samples", 20),
                temperature=self.model_config.get("temperature", 1.0),
                top_k=self.model_config.get("top_k", 50),
                top_p=self.model_config.get("top_p", 1.0),
            )

            all_quantiles.append(quantiles.detach().cpu())
            all_means.append(mean.detach().cpu())

            del chunk, quantiles, mean
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        mean = torch.cat(all_means, dim=0)
        quantiles = torch.cat(all_quantiles, dim=0)
        levels = self._model_quantile_levels()

        if self.fcst_type in ["point", "mean"]:
            output = self._restore_point_output_shape(mean, meta)
        else:
            idx = [levels.index(q) for q in self.quantile_levels]
            output = self._restore_quantile_output_shape(quantiles[..., idx], meta)

        if not with_quantiles:
            return output
        idx = [levels.index(q) for q in self.quantiles]
        return output, self._restore_quantile_output_shape(quantiles[..., idx], meta)

    def _model_quantile_levels(self):
        """Levels requested from Chronos: the point-forecast levels plus any requested quantiles."""
        return sorted(set(self.quantile_levels) | set(self.quantiles or []))

    def predict(self, context_df, return_type="dataframe"):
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
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)

                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting batch {i}, input shape {batch_x.shape}---")

                if self.quantiles:
                    outputs, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_preds.append(self._inverse_quantiles(q_out[:, -self.pred_len:].detach().cpu().numpy()))
                else:
                    outputs = self._make_prediction(batch_x)

                if outputs.ndim == 4:
                    if 0.5 in self.quantile_levels:
                        q_idx = self.quantile_levels.index(0.5)
                    else:
                        q_idx = len(self.quantile_levels) // 2
                    outputs = outputs[..., q_idx]  # (B, H, C)

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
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

        return_type = return_type.lower()
        q_arr = np.concatenate(q_preds, axis=0).astype(np.float32) if self.quantiles else None
        if return_type == "array":
            return (preds.astype(np.float32), q_arr) if self.quantiles else preds.astype(np.float32)

        elif return_type == "dataframe":
            future_df_pred = self.future_df_all.copy()
            future_df_pred["data"] = preds.flatten()
            wide = long_to_wide(future_df_pred)
            if self.quantiles:
                wide = self._with_quantile_columns(wide, self.future_df_all, q_arr)
            return wide

        else:
            raise ValueError("return_type must be either 'array' or 'dataframe'")

    def rolling_predict(
        self,
        data_df,
        rolling_strategy=None,
        norm=False,
        return_type="array",
    ):
        self.rolling_strategy = rolling_strategy
        self.norm = norm

        test_loader = self._prepare_test_data_rolling(data_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
            f"X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
            f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        preds = []
        trues = []
        q_preds = []

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)

                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting batch {i}, input shape {batch_x.shape}---")

                if self.quantiles:
                    outputs, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_preds.append(self._inverse_quantiles(q_out[:, -self.pred_len:].detach().cpu().numpy()))
                else:
                    outputs = self._make_prediction(batch_x)

                if outputs.ndim == 4:
                    if 0.5 in self.quantile_levels:
                        q_idx = self.quantile_levels.index(0.5)
                    else:
                        q_idx = len(self.quantile_levels) // 2
                    outputs = outputs[..., q_idx]  # (B, H, C)

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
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

            P = np.transpose(preds, (0, 2, 1))
            T = np.transpose(trues, (0, 2, 1))

            pred_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}
            true_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}

            for j, name in enumerate(self.feat_col_name):
                pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
                true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

            pred_df = pd.DataFrame(pred_data)
            true_df = pd.DataFrame(true_data)

            return pred_df, true_df

        else:
            raise ValueError("return_type must be either 'array' or 'dataframe'")
