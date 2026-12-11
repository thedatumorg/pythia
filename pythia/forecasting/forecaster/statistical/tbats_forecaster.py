

from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("tbats")
class TBATSForecaster(StatisticalForecaster):
    """
    TBATS — Trigonometric seasonality, Box-Cox transformation, ARMA errors, Trend, and Seasonal components.

    Overview:
        TBATS is a modification of the BATS state space model that uses trigonometric 
        functions to model seasonal components. This approach allows for the decomposition 
        of complex seasonal patterns (such as non-integer seasonal periods, high-frequency 
        seasonality, or multiple seasonal cycles) more efficiently than standard 
        dummy variable approaches, reducing the number of parameters required.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the TBATS model. Supported keys include:
        - model : str
            Model identifier, e.g., "tbats".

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
    .. [1] De Livera, A. M., Hyndman, R. J., & Snyder, R. D. (2011).
       "Forecasting time series with complex seasonal patterns using exponential smoothing."
       Journal of the American Statistical Association, 106(496), 1513-1527.
    """

    _tags = {"python_dependencies": ["pmdarima"], "capability:probabilistic": True}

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
        
        self.model_type = "bats"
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

