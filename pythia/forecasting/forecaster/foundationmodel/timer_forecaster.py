import torch
import pandas as pd
import numpy as np

from transformers import AutoModelForCausalLM
from .deeplearning_base import FoundationModelForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)


MIN_CONTEXT_LENGTH = 96

@register("timer")
class TimerForecaster(FoundationModelForecaster):
    """
    Timer — generative pretrained Transformer for time series (zero-shot).

    Overview:
        A decoder-only Transformer pretrained with next-token prediction on large-scale series, used
        autoregressively to produce the horizon. Weights are loaded from Hugging Face
        (default ``thuml/timer-base-84m``); ``max_context_length`` caps the context.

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
        - model_name ["Timer"]
        - pretrained_path ["thuml/timer-base-84m"]
        - batch_size [32]
        - max_context_length [2880]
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

    _tags = {"python_dependencies": ["transformers"]}

    def __init__(self,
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
                 random_state=42):

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.model_config = model_config
        self.dataset_config = dataset_config if dataset_config is not None else {}
        self.num_features = num_features

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "timer",
            "pretrained_path": "thuml/timer-base-84m",
            "batch_size": 32,
            "max_context_length": 2880,
        }, model_config)

        self.freq = self.dataset_config.setdefault("frequency", "t")
        self.model_config["freq"] = self.freq

        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None

        if self.verbose:
            model_name = self.model_config.get("model_name", "Timer")
            logger.debug(f"Initializing {model_name} forecaster")
            logger.debug(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        pass

    def _initialize_model(self):
        """Initialize Timer pretrained model"""
        self.model_config["pretrained_path"] = self.model_config.get("pretrained_path", "thuml/timer-base-84m")
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.max_context_length = self.model_config.setdefault("max_context_length", 2880)
        model = AutoModelForCausalLM.from_pretrained(self.model_config["pretrained_path"], trust_remote_code=True)
        model.to(self.device)
        model.eval()
        self.model = model

    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        """perform zero-shot forecasting. No need for training"""
        self._initialize_model()
        logger.debug("Initialize model for Zero-shot forecasting.")
        return self

    def _check_batch(self, batch_x):
        """Timer is univariate, so flatten channels into independent series"""

        # prepare input series
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.permute(0, 2, 1).contiguous()  # batch_size, n_channels, seq_len
        batch_x_flatten = batch_x.reshape(batch_size * n_channels, seq_len)

        # NOTE: Timer requires at least 96 input tokens
        # padding: repeat the first observed value
        if batch_x_flatten.shape[-1] < MIN_CONTEXT_LENGTH:
            pad_len = MIN_CONTEXT_LENGTH - batch_x_flatten.shape[-1]
            left_pad = batch_x_flatten[:, :1].repeat(1, pad_len)
            batch_x_flatten = torch.cat([left_pad, batch_x_flatten], dim=-1)


        if batch_x_flatten.shape[-1] > self.max_context_length:
            batch_x_flatten = batch_x_flatten[:, -self.max_context_length:]

        return batch_x_flatten





    def _make_prediction(self, batch_x):

        batch_size, seq_len, n_channels = batch_x.shape

        batch_x_flatten_input = self._check_batch(batch_x)

        prediction = self.model.generate(
            batch_x_flatten_input,
            max_new_tokens=self.pred_len
        )
        prediction = prediction[:, -self.pred_len:]
        prediction = prediction.reshape(batch_size, n_channels, self.pred_len)
        output = prediction.permute(0, 2, 1).contiguous()
        return output

    def rolling_predict(self,
                        data_df,
                        rolling_strategy=None,
                        norm=None,
                        return_type="array"):
        """Multi step prediction across IDs. Rolling."""

        self.rolling_strategy = rolling_strategy
        # norm=None: normalise exactly when fit() did (norm enabled and a fitted scaler exists)
        if norm is None:
            norm = bool(getattr(self, "norm", False)) and getattr(self, "scaler", None) is not None
        self.norm = norm

        test_loader = self._prepare_test_data_rolling(data_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        preds = []
        trues = []

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)
                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting {i} batch, shape of {batch_x.shape}---")

                outputs = self._make_prediction(batch_x)

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = self.scaler.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = self.scaler.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        if self.verbose and preds.size > 0:
            logger.debug(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")

        if return_type == "array":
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
            raise ValueError(f"Currently not support return_type={return_type}.")

    def predict(self, context_df, return_type="dataframe"):
        """Forecast ``pred_len`` steps after the end of ``context_df`` (per series id).

        This model's inference is implemented in :meth:`rolling_predict`; see
        :meth:`BaseForecaster._predict_via_rolling`.
        """
        return self._predict_via_rolling(context_df, return_type=return_type)

