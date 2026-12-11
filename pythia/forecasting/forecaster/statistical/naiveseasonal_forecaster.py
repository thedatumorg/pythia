

from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("naiveseasonal", "naive_seasonal")
class NaiveSeasonalForecaster(StatisticalForecaster):
    """
    NaiveSeasonal — Seasonal Naive forecasting.

    Overview:
        The Seasonal Naive method forecasts future values by repeating the values 
        observed in the most recent seasonal cycle. For example, the forecast for 
        this month is simply the value observed in the same month last year. It 
        is highly effective for data with strong, stable seasonality and serves as 
        a robust benchmark for complex seasonal models.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the NaiveSeasonal model. Supported keys include:
        - model : str
            Model identifier, e.g., "NaiveSeasonal".
        - aliases : list of str
            Alternative names, e.g., ["naive_seasonal"].
        - K : int
            The seasonal period (e.g., 12 for monthly data). This is typically 
            overridden by the detected frequency of the dataset.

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
    .. [1] Hyndman, R. J., & Athanasopoulos, G. (2018).
       "Forecasting: principles and practice."
       OTexts.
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
        
        self.model_type = "naive_seasonal"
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
        logger.debug(f"Found seasonal period: {self.seasonal_period}. Update parameter K from {self.model_config['K']} to {self.seasonal_period}.")

        # update sequence length for statistical methods
        self.model_config["K"] = self.seasonal_period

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

