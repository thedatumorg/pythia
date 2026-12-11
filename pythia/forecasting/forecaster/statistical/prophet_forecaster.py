import pandas as pd
import numpy as np

from prophet import Prophet

from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("prophet")
class ProphetForecaster(StatisticalForecaster):
    """
    Prophet — additive decomposable model with trend, seasonality and holidays.

    Overview:
        Fits a piecewise-linear trend plus Fourier-series seasonal components (Meta's ``prophet``
        package). A fresh Prophet model is fitted per channel, using the observation timestamps.

    Parameters
    ----------
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - max_seq_len [derived]
        - min_seq_len [None]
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

    _tags = {"python_dependencies": ["prophet"], "capability:probabilistic": True}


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
        
        self.model_type = "prophet"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config.copy()
        self.model_config = model_config.copy()
        self.freq = dataset_config.get("frequency", "Y")
        self.num_features=num_features

        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)
        logger.debug('%s %s', "Found seasonal period: ", self.seasonal_period)

        # update sequence length for statistical methods
    
        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence
        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len
        self.min_seq_len = self.model_config.get("min_seq_len", None) # minimum input length given seasonality for analysis
        if min_seq_len:
            self.min_seq_len = max(min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len


        self.model = None
        self.model_fit = None
        self.scaler = None
        self.results = None
        # Store the historical data for updating
        self.historical_data = None

        # initialize model
        self._initialize_model()    


    def _initialize_model(self):

        # remove the unnecessary key-value

        self.model_config.pop('model', None)
        self.model_config.pop('max_seq_len', None)

        # initialize with model config
        if self.model_config == {}:
            model = Prophet()
        else:
            model = Prophet(**self.model_config)
        
        self.model = model
        return 

    def _fit_model(self, train_series, train_timestamp=None, prev_model_fit=None):
        # prev_model_fit (warm start passed by StatisticalForecaster) is not supported by this model and is ignored.

        assert isinstance(train_series, (list, np.ndarray))

        # Prophet object can only be fit once. Instantiate a new object every time.
        self._initialize_model()

        # prepare the special df format for prophet
        input_df = pd.DataFrame({"ds": pd.to_datetime(train_timestamp), "y": train_series.reshape(-1,)})
        
        model_fit = self.model.fit(input_df)
        
        return self.model, model_fit

    def _predict_model(self, x_data, x_timestamp=None, model_fit=None):
        # StatisticalForecaster passes the fitted model of the current channel
        fit = model_fit if model_fit is not None else self.model_fit

        # prepare the future df for prophet (including both history and future)
        input_future = fit.make_future_dataframe(periods=self.pred_len, freq=self.freq)
        
        # make sure that the future df is properly generated
        if len(input_future) - len(x_data) != self.pred_len:
            raise ValueError(f"Future dataframe not properly generated. Future dataframe length: {len(input_future)} | x_seq length: {len(x_data)}")

        # make prediction
        y_pred = fit.predict(input_future)["yhat"].to_numpy() 

        # fetch the horizon
        # shape (pred_len,) like StatisticalForecaster._predict_model (channels are stacked by the base)
        y_pred = np.array(y_pred[-self.pred_len:]).reshape(self.pred_len,)
        return y_pred

    def _predict_model_quantiles(self, x_data, x_timestamp=None, model_fit=None):
        """Quantiles of Prophet's posterior predictive samples: shape (pred_len, Q)."""
        fit = model_fit if model_fit is not None else self.model_fit
        input_future = fit.make_future_dataframe(periods=self.pred_len, freq=self.freq)
        state = np.random.get_state()  # Prophet samples with numpy's global generator
        try:
            np.random.seed(self.random_state)
            samples = fit.predictive_samples(input_future)["yhat"][-self.pred_len:]  # (pred_len, n_samples)
        finally:
            np.random.set_state(state)
        return np.sort(self._quantiles_from_samples(samples, axis=1), axis=-1)




