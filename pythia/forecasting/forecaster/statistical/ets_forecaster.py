
from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("ets")
class ETSForecaster(StatisticalForecaster):
    """
    ETS — Exponential Smoothing (Error, Trend, Seasonal).

    Overview:
        ETS models are a family of time series forecasting methods that generate 
        forecasts using weighted averages of past observations, with the weights 
        decaying exponentially as the observations get older. The method explicitly 
        models the Error, Trend, and Seasonal components, allowing for various 
        combinations (e.g., additive or multiplicative) to capture different 
        time series characteristics.

    Parameters
    ----------
    seq_len : int, default=96
        Length of the input sequence.
    label_len : int, default=0
        Placeholder for compatibility.
    pred_len : int, default=96
        Forecast horizon.
    max_seq_len : int, default=2000
        Maximum length of the input sequence to be used for fitting.
    num_features : int, default=1
        Number of input features (channels) in each time series.
    device : str, optional
        Device identifier. Generally unused for CPU-bound statistical methods.
    model_config : dict, optional
        Configuration parameters for the ETS model. Supported keys include:
        - model : str
            Model identifier, e.g., "ets".
        - error : str
            The type of error component (e.g., "add", "mul").
        - trend : str or None
            The type of trend component (e.g., "add", "mul", or None).
        - damped_trend : bool
            Whether the trend should be damped.
        - initialization_method : str
            Method for initialization (e.g., "estimated").
        - initial_level : float or None
            Initial level value.
        - initial_trend : float or None
            Initial trend value.
        - initial_seasonal : float or None
            Initial seasonal value.
        - bounds : dict or None
            Bounds for parameters.
        - dates : array-like or None
            Dates associated with the time series.
        - missing : str
            Method for handling missing values (e.g., "none").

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
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Hyndman, R. J., & Athanasopoulos, G. (2018).
       "Forecasting: principles and practice."
       OTexts.
    """
    _tags = {"capability:probabilistic": True}  # quantiles=[...] (see StatisticalForecaster._predict_model_quantiles)

    def __init__(self, 
                 seq_len=96,
                 label_len=0,
                 pred_len=96,
                 max_seq_len=2000,
                 num_features=1,
                 device=None, 
                 model_config=None, 
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 random_state=42):
        
        self.model_type = 'ets'
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.max_seq_len = max_seq_len
        self.num_features=num_features
        self.freq = dataset_config.get("frequency", "Y")

        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)
        logger.debug('%s %s', "Found seasonal period: ", self.seasonal_period)
        
        self.model_config = model_config if model_config is not None else {}
        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence
        if isinstance(self.max_seq_len, float) or self.max_seq_len <= 5:
            # multiply factor if max_seq_len is given as a float between 0 and 1, or a small integer that doesn't make sense as an absolute length
            self.max_seq_len = int(self.pred_len * self.max_seq_len) 
        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len
        
        self.min_seq_len = self.model_config.setdefault("min_seq_len", None) # minimum input length given seasonality for analysis
        if self.min_seq_len:
            self.min_seq_len = max(self.min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len


        # initialize model
        self._initialize_model()   

        self.dataset_config = dataset_config
        
        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None