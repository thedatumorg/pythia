import copy
import numpy as np


from .statistical_base import StatisticalForecaster

from ..base import register

from ...models.KalmanFilter import KalmanFilterModel
import logging

logger = logging.getLogger(__name__)

@register("kalmanfilter", "kalman", "kalman_filter")
class KalmanFilterForecaster(StatisticalForecaster):
    """
    Kalman Filter — Recursive state estimation for time series forecasting.

    Overview:
        The Kalman Filter is an optimal estimation algorithm that infers the hidden 
        state of a linear dynamic system from a series of noisy measurements. For 
        time series forecasting, it models the series (e.g., level, trend, velocity) 
        as a state vector that evolves over time. It recursively updates these state 
        estimates using new observations, allowing for efficient online learning and 
        prediction.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the Kalman Filter model. Supported keys include:
        - model : str
            Model identifier, e.g., "kalman_filter".
        - aliases : list of str
            Alternative names, e.g., ["kalmanfilter", "kalman"].

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - frequency : str
            Time series frequency indicator (e.g., "Y", "M", "D").
    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    min_seq_len : int, optional
        Minimum sequence length constraint. If provided, overrides default calculations.
    random_state : int, default=42
        Random seed for reproducibility.
    seq_len : int, optional
        Length of the input sequence.
    pred_len : int, optional
        Forecast horizon.
    label_len : int, optional
        Placeholder for compatibility.
    num_features : int, default=1
        Number of input features (channels) in each time series.
    device : str, optional
        Device identifier. Generally unused for CPU-bound statistical methods.

    References
    ----------
    .. [1] Kalman, R. E. (1960).
       "A New Approach to Linear Filtering and Prediction Problems."
       Transactions of the ASME–Journal of Basic Engineering, 82(Series D), 35-45.
    """

    _tags = {"capability:probabilistic": True}  # quantiles=[...] (see StatisticalForecaster._predict_model_quantiles)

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
        
        self.model_type = "kalmanfilter"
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

        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence
        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len
        self.min_seq_len = self.model_config.get("min_seq_len", None) # minimum input length given seasonality for analysis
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

        self.model_config.pop('model', None)
        self.model_config.pop('aliases', None)
        self.model_config.pop('max_seq_len', None)

        if self.model_config == {}:
            dt = 1
            self.model_config = {
                'F': np.array([[1, dt, 0],
                  [0, 1, dt],
                  [0, 0, 1]]),
                'H': np.array([[1, 0, 0]]),
                'Q': np.array([[0.05, 0.05, 0.0],
                  [0.05, 0.05, 0.0],
                  [0.0, 0.0, 0.0]]),
                'R': np.array([[0.5]])
            }

        
    def _fit_model(self, 
                   train_series, 
                   train_timestamp=None,
                   prev_model_fit=None):
        # prev_model_fit (warm start passed by StatisticalForecaster) is not supported by this model and is ignored.

        logger.debug('%s %s', "Fitting Kalman Filter model with config:", self.model_config)
        
        raw_model = KalmanFilterModel(**self.model_config)

        model_fitted = copy.deepcopy(raw_model)

        model_fitted.fit(train_series)

        return raw_model, model_fitted

