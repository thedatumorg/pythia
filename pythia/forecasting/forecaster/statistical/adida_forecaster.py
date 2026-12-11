from .statistical_base import StatisticalForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("adida")
class ADIDAForecaster(StatisticalForecaster):
    """
    ADIDA — Aggregate–Disaggregate Intermittent Demand Approach for forecasting sparse demand signals.

    Overview:
        ADIDA is a classical statistical method designed for *intermittent demand*
        forecasting, where observations contain many zeros and sporadic non-zero
        events. The approach first aggregates the time series into non-overlapping
        windows to stabilize variability, applies a simple forecasting model at the
        aggregated level, and then disaggregates the forecast back to the original
        scale. This process improves robustness for highly erratic and low-volume
        demand patterns, making ADIDA a widely used baseline in intermittent
        demand research and industry applications.

    Parameters
    ----------
    model_config : dict, optional
        Hyperparameters specific to ADIDA. Supported keys include:
        - model : str
        - n_windows : int  
            Number of aggregation windows.
        - levels : list[int]  
            Confidence levels for prediction intervals.

        If None, defaults are used. See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to invert normalization on outputs.
    sampling : str, default="none"
        Strategy for window sampling during training.
    sampling_rate : float, default=1.0
        Fraction of available windows to sample.
    verbose : bool, default=True
        Whether to print progress logs.

    min_seq_len : int, optional
        Minimum sequence length required by the method.
    seq_len : int, optional
        Historical window length.
    pred_len : int, optional
        Forecast horizon.
    label_len : int, optional
        Conditioning length (unused for ADIDA).
    num_features : int, default=1
        Number of input channels (ADIDA supports univariate series).
    random_state : int, default=42
        Random seed for reproducibility.
    device : str, optional
        Included for API compatibility; not used for statistical models.

    References
    ----------
    .. [1] Nikolopoulos, K., Syntetos, A. A., Boylan, J. E., Petropoulos, F., &
            Assimakopoulos, V. (2011). *An aggregate–disaggregate intermittent demand approach (ADIDA) to forecasting: an empirical proposition and analysis.* Journal of the Operational Research Society, 62(3), 544–554.
    """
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
        
        self.model_type = "adida"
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
