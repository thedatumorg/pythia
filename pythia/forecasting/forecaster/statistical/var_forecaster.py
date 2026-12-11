import numpy as np
from statsmodels.tsa.api import VAR

from ..base import register
from .statistical_base import StatisticalForecaster
import logging

logger = logging.getLogger(__name__)

@register("var")
class VARForecaster(StatisticalForecaster):
    """
    VAR — Vector AutoRegression for multivariate series.

    Overview:
        Models every channel as a linear function of the lagged values of all channels, capturing
        cross-channel dependence (statsmodels ``VAR``). The lag order is fixed (``lags``) or chosen by an
        information criterion (``ic``, ``maxlags``). Requires at least two channels.

    Parameters
    ----------
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - max_seq_len [derived]
        - min_seq_len [None]
        - lags [7]
        - trend ["c"]
        - ic [None]
        - maxlags [None]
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
    min_seq_len : int, optional
        Minimum history length given to the model; defaults to a value derived from
        the seasonal period.
    random_state : int, default=42
        Random seed for reproducibility.
    seq_len : int
        Length of the input (look-back) window.
    pred_len : int
        Forecast horizon.
    label_len : int
        Length of the decoder start-token segment; unused by models without a decoder.
    num_features : int, optional
        Number of channels per series.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    """

    _tags = {"capability:univariate": False, "capability:probabilistic": True}  # VAR needs >= 2 channels

    def __init__(self, 
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 min_seq_len=None, 
                 random_state=42,
                 seq_len=None,
                 pred_len=None,
                 label_len=None,
                 num_features=1,
                 device=None):
        
        self.model_type = "var"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.model_config = model_config if model_config is not None else {}
        self.freq = dataset_config.get("frequency", "Y")
        self.num_features=num_features

        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)

        # update sequence length for statistical methods
        self.model_config["seasonal_period"] = self.seasonal_period
        
        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence
        if isinstance(self.max_seq_len, float) or self.max_seq_len <= 5:
            # multiply factor if max_seq_len is given as a float between 0 and 1, or a small integer that doesn't make sense as an absolute length
            self.max_seq_len = int(self.pred_len * self.max_seq_len) 
        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len

        logger.debug('%s %s', "max seq len: ", self.max_seq_len)
        self.min_seq_len = self.model_config.setdefault("min_seq_len", None) # minimum input length given seasonality for analysis
        if min_seq_len:
            self.min_seq_len = max(min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len

        # initialize model
        self._initialize_model()    
    
        self.model = None
        self.model_fit = None
        self.scaler = None
        self.results = None
        # Store the historical data for updating
        self.historical_data = None

    def _initialize_model(self):
        """Initialize VAR-specific configuration.

        Do not call the parent _initialize_model(), because the parent
        validates model_type against univariate statistical models.
        """
        self.model_config.setdefault("lags", 7)
        self.model_config.setdefault("trend", "c")
        self.model_config.setdefault("ic", None)      # e.g., None, "aic", "bic"
        self.model_config.setdefault("maxlags", None) # used if ic is not None
        self.model_config.setdefault("max_seq_len", self._calculate_max_seq_len(self.pred_len))

        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence
        if isinstance(self.max_seq_len, float) or self.max_seq_len <= 5:
            # multiply factor if max_seq_len is given as a float between 0 and 1, or a small integer that doesn't make sense as an absolute length
            self.max_seq_len = int(self.pred_len * self.max_seq_len) 
        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len

        logger.debug('%s %s', "max seq len: ", self.max_seq_len)
        self.min_seq_len = self.model_config.setdefault("min_seq_len", None) # minimum input length given seasonality for analysis
        if self.min_seq_len:
            self.min_seq_len = max(self.min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len


        self.model = None
        self.model_fit = None

        if self.verbose:
            logger.debug("Model type: var")
            logger.debug(f"Horizon: {self.pred_len}")
            logger.debug(f"Model config: {self.model_config}")

    def _get_safe_lags(self, n_timesteps, n_channels):
        """Choose a safe lag order for VAR.

        VAR has roughly n_channels * lag parameters per equation,
        so high-dimensional MTS requires reducing lag aggressively.
        """
        trend = self.model_config.get("trend", "c")
        trend_params = 0 if trend == "n" else 1

        # Need enough degrees of freedom:
        # effective samples ≈ T - p
        # params per equation ≈ C * p + trend_params
        # require T - p > C * p + trend_params
        # => T > (C + 1) * p + trend_params
        max_safe_lags = int((n_timesteps - trend_params - 1) // (n_channels + 1))

        if max_safe_lags < 1:
            raise ValueError(
                "Not enough history to identify even a VAR(1): "
                f"T={n_timesteps}, C={n_channels}, trend={trend!r}. "
                "Increase max_seq_len so that T > C + trend_parameters + 1, "
                "or reduce the number of channels."
            )

        requested_lags = self.model_config.get("lags", 7)
        if requested_lags is None:
            requested_lags = self.model_config.get("maxlags", max_safe_lags)

        safe_lags = min(int(requested_lags), max_safe_lags)

        if safe_lags < requested_lags and self.verbose:
            logger.warning(f"⚠️ [VAR] Reducing lags from {requested_lags} to {safe_lags} "
                f"for T={n_timesteps}, C={n_channels}.")

        return safe_lags

    def _fit_model_channelwise(self, train_series, train_timestamp=None):
        """Fit one joint VAR model on all channels.

        Parameters
        ----------
        train_series : np.ndarray
            Shape must be (n_timesteps, n_channels).

        Returns
        -------
        model, model_fit
            statsmodels VAR model and fitted VARResults.
        """
        train_series = np.asarray(train_series, dtype=np.float64)

        if train_series.ndim == 1:
            raise ValueError(
                "VAR requires multivariate input with shape (n_timesteps, n_channels). "
                "Got 1D input."
            )

        if train_series.ndim != 2:
            raise ValueError(f"Expected 2D train_series for VAR, got {train_series.shape}")

        n_timesteps, n_channels = train_series.shape

        if n_channels < 2:
            raise ValueError(
                f"VAR requires at least 2 channels, got n_channels={n_channels}."
            )

        if not np.isfinite(train_series).all():
            raise ValueError("NaN/Inf found in train_series for VAR.")

        lags = self._get_safe_lags(n_timesteps, n_channels)
        trend = self.model_config.get("trend", "c")

        if trend != "n":
            is_const_col = np.nanstd(train_series, axis=0) < 1e-8
            if np.any(is_const_col):
                logger.warning(f"⚠️ [VAR] Found {is_const_col.sum()} constant columns. "
                    "Using trend='n' instead of trend='c'.")
                trend = "n"

        ic = self.model_config.get("ic", None)

        model = VAR(train_series)

        if ic is not None:
            maxlags = self.model_config.get("maxlags", lags)
            maxlags = min(int(maxlags), lags)
            model_fit = model.fit(maxlags=maxlags, ic=ic, trend=trend)
        else:
            model_fit = model.fit(maxlags=lags, trend=trend)

        self.is_channelwise = False
        self.n_channels = n_channels

        return model, model_fit

    def _predict_model_channelwise(self, x_data, x_timestamp=None, model_fits=None):
        """Predict using a fitted joint VAR model.

        Returns
        -------
        y_pred : np.ndarray
            Shape: (pred_len, n_channels).
        """
        x_data = np.asarray(x_data, dtype=np.float64)

        if model_fits is None:
            model_fits = self.model_fit

        if x_data.ndim != 2:
            raise ValueError(f"Expected 2D x_data for VAR, got {x_data.shape}")

        n_timesteps, n_channels = x_data.shape

        lag_order = getattr(model_fits, "k_ar", None)
        if lag_order is None or lag_order <= 0:
            lag_order = self.model_config.get("lags", 1)

        if n_timesteps < lag_order:
            raise ValueError(
                f"Not enough history for VAR forecast: "
                f"n_timesteps={n_timesteps}, lag_order={lag_order}"
            )

        y_pred = model_fits.forecast(
            y=x_data[-lag_order:],
            steps=self.pred_len
        )

        y_pred = np.asarray(y_pred, dtype=float).reshape(self.pred_len, n_channels)
        return y_pred

    def _predict_model_channelwise_quantiles(self, x_data, x_timestamp=None, model_fits=None):
        """Quantile forecasts of the joint VAR model (Gaussian intervals): shape (pred_len, n_channels, Q)."""
        x_data = np.asarray(x_data, dtype=np.float64)
        if model_fits is None:
            model_fits = self.model_fit
        lag_order = getattr(model_fits, "k_ar", None) or self.model_config.get("lags", 1)

        def bounds(alpha):
            _, lower, upper = model_fits.forecast_interval(y=x_data[-lag_order:], steps=self.pred_len, alpha=alpha)
            return lower, upper
        return np.sort(self._quantiles_from_intervals(bounds), axis=-1)
