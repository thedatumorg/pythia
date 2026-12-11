
from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("arima")
class ArimaForecaster(StatisticalForecaster):
    """
    ARIMA — AutoRegressive Integrated Moving Average for time series forecasting.

    Overview:
        ARIMA (AutoRegressive Integrated Moving Average) is a class of statistical 
        models for analyzing and forecasting time series data. It explicitly captures 
        temporal structures using three components: AutoRegression (AR) which uses 
        dependencies between an observation and a number of lagged observations; 
        Integrated (I) which uses differencing of raw observations to make the time 
        series stationary; and Moving Average (MA) which uses dependency between an 
        observation and a residual error from a moving average model applied to 
        lagged observations.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the ARIMA model. Supported keys include:
        - model : str
            Model identifier, e.g., "ARIMA".
        - family : str
            Model family identifier, e.g., "stats".
        - order : tuple or list of int
            The (p, d, q) order of the model for the number of AR parameters, 
            differences, and MA parameters.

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
        Placeholder for compatibility; often unused in pure statistical ARIMA implementations.
    num_features : int, optional
        Number of input features (channels) in each time series.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). Often unused for statistical 
        methods dependent on CPU-bound libraries like statsmodels.

    References
    ----------
    .. [1] Box, G. E. P., & Jenkins, G. M. (1970). 
       "Time Series Analysis: Forecasting and Control." 
       Holden-Day.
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
                 num_features=None,
                 device=None):
        
        self.model_type = "arima"
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.model_config = model_config
        self.freq = dataset_config.get("frequency", "Y")
        self.num_features=num_features

        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)
        logger.debug('%s %s', "Found seasonal period: ", self.seasonal_period)

        # update sequence length for statistical methods
        self.model_config["seasonal_period"] = self.seasonal_period
        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence
        if isinstance(self.max_seq_len, float) or self.max_seq_len <= 5:
            # multiply factor if max_seq_len is given as a float between 0 and 1, or a small integer that doesn't make sense as an absolute length
            self.max_seq_len = int(self.pred_len * self.max_seq_len) 

        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len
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

