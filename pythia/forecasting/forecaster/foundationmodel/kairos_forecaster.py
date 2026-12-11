import torch
import pandas as pd
import numpy as np


from ...utils.frame import long_to_wide
from ...models.kairos import AutoModel

from .deeplearning_base import FoundationModelForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)


@register("kairos")
class KairosForecaster(FoundationModelForecaster):
    """
    Kairos — pretrained time-series foundation model with adaptive tokenisation (zero-shot).

    Overview:
        Kairos uses dynamic patching and instance-adaptive positional encodings to handle series with
        heterogeneous information density. Pretrained weights are loaded from Hugging Face
        (default ``mldi-lab/Kairos_50m``).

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
        - batch_size [16]
        - pretrained_path ["mldi-lab/Kairos_50m"]
        - trust_remote_code [True]
        - preserve_positivity [True]
        - average_with_flipped_input [True]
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

    _tags = {"python_dependencies": ["einops", "jaxtyping", "transformers"], "capability:probabilistic": True}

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
            "model": "kairos",
            "pretrained_path": "mldi-lab/Kairos_50m",
            "batch_size": 16,
            "trust_remote_code": True,
            "preserve_positivity": True,
            "average_with_flipped_input": True,
        }, model_config)

        self.freq = self.dataset_config.setdefault("frequency", "t")
        self.model_config["freq"] = self.freq
        self.batch_size = self.model_config.setdefault("batch_size", 16)

        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None
        self.model = None

        if self.verbose:
            model_name = self.model_config.get("model", "kairos")
            logger.debug(f"Initializing {model_name} forecaster")
            logger.debug(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        pass

    def _initialize_model(self):
        pretrained_path = self.model_config.setdefault("pretrained_path", "mldi-lab/Kairos_50m")
        trust_remote_code = self.model_config.setdefault("trust_remote_code", True)
        self.model = AutoModel.from_pretrained(pretrained_path, trust_remote_code=trust_remote_code)

        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        self._initialize_model()
        if self.verbose:
            logger.debug("Initialized Kairos model for zero-shot forecasting.")
        return self

    def _build_batch_for_kairos(self, batch_x):
        """
            Channel independent input formatting for Kairos.
        """
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.contiguous().permute(0, 2, 1).reshape(batch_size * n_channels, seq_len)
        return batch_x.float()

    def _make_prediction(self, batch_x):
        batch_size, seq_len, n_channels = batch_x.shape
        kairos_input = self._build_batch_for_kairos(batch_x).to(self.device)
        with torch.no_grad():
            forecast = self.model(
                past_target=kairos_input.clone().detach(),
                prediction_length=self.pred_len,
                generation=True,
                preserve_positivity=self.model_config.get("preserve_positivity", True),
                average_with_flipped_input=self.model_config.get("average_with_flipped_input", True)
            )
        raw: torch.Tensor = forecast["prediction_outputs"]          # (B*C, Q_grid, H)
        outputs = raw.mean(dim=1)
        outputs = outputs.reshape(batch_size, n_channels, self.pred_len).permute(0, 2, 1)
        if not getattr(self, "quantiles", None):
            return outputs
        # Kairos forecasts a fixed grid of quantile levels (config.quantiles): requested levels from that grid
        grid = np.asarray(self.model.config.quantiles, dtype=float)
        g = raw.reshape(batch_size, n_channels, len(grid), self.pred_len).permute(0, 3, 1, 2)  # (B, H, C, Q_grid)
        q_out = self._quantiles_from_grid(g.float().cpu().numpy(), grid)
        return outputs, q_out

    def predict(self, context_df, return_type="dataframe"):
        test_loader = self._prepare_test_data(context_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
            f"X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
            f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        preds = []
        trues = []
        q_preds = []  # quantile forecasts (B, H, C, Q), with quantiles=[...]

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)

                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting batch {i}, input shape {batch_x.shape}---")

                outputs = self._make_prediction(batch_x)
                if isinstance(outputs, tuple):
                    outputs, q_out = outputs
                    q_preds.append(self._inverse_quantiles(q_out))

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(
                            outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])]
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

        q_arr = np.concatenate(q_preds, axis=0).astype(np.float32) if q_preds else None

        return_type = return_type.lower()
        if return_type == "array":
            return (preds.astype(np.float32), q_arr) if q_arr is not None else preds.astype(np.float32)

        elif return_type == "dataframe":
            future_df_pred = self.future_df_all.copy()
            future_df_pred["data"] = preds.flatten()
            future_long = future_df_pred
            future_df_pred = long_to_wide(future_df_pred)
            if q_arr is not None:
                future_df_pred = self._with_quantile_columns(future_df_pred, future_long, q_arr)
            return future_df_pred

        else:
            raise ValueError("return_type must be either 'array' or 'dataframe'")

    def rolling_predict(
        self,
        data_df,
        rolling_strategy=None,
        norm=False,
        return_type="array",
    ):
        """Multi-step rolling prediction across IDs."""
        self.rolling_strategy = rolling_strategy
        self.norm = norm

        test_loader = self._prepare_test_data_rolling(data_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | "
            f"X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | "
            f"fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        preds = []
        trues = []
        q_preds = []  # quantile forecasts (B, H, C, Q), with quantiles=[...]

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)

                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting batch {i}, input shape {batch_x.shape}---")

                outputs = self._make_prediction(batch_x)
                if isinstance(outputs, tuple):
                    outputs, q_out = outputs
                    q_preds.append(self._inverse_quantiles(q_out))

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(
                            outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])]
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

        if q_preds:
            self.last_quantile_preds_ = np.concatenate(q_preds, axis=0).astype(np.float32)

        if return_type == "array":
            if q_preds:
                return preds.astype(np.float32), trues.astype(np.float32), self.last_quantile_preds_
            return preds.astype(np.float32), trues.astype(np.float32)

        elif return_type == "dataframe":
            N, H, C = preds.shape
            if getattr(self, "feat_col_name", None) is None:
                self.feat_col_name = [f"f{c}" for c in range(C)]

            P = np.transpose(preds, (0, 2, 1))  # (N, C, H)
            T = np.transpose(trues, (0, 2, 1))  # (N, C, H)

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
        
    