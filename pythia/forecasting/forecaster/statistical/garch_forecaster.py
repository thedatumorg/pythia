

from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("garch")
class GArchForecaster(StatisticalForecaster):
    """
    GARCH — Generalized Autoregressive Conditional Heteroskedasticity models for time-varying variance forecasting.

    Overview:
        ARCH-family models capture *heteroskedasticity*, where the variance of a
        time series changes over time—typically exhibiting volatility clustering.
        The ARCH model (Engle, 1982) models variance as a function of past squared
        residuals, while the GARCH extension (Bollerslev, 1986) incorporates both
        past variance and residual information for greater stability. These models
        are widely used for financial and econometric forecasting tasks where
        modeling volatility is as important as modeling the mean dynamics.

    Parameters
    ----------
    model_config : dict, optional
        Dictionary of model hyperparameters. If None, defaults are used. See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to invert normalization on outputs.
    sampling : str, default="none"
        Strategy for sampling training windows.
    sampling_rate : float, default=1.0
        Fraction of windows sampled.
    verbose : bool, default=True
        Whether to print training and fitting logs.

    min_seq_len : int, optional
        Minimum sequence length required by the model.
    seq_len : int, optional
        Historical window length.
    pred_len : int, optional
        Prediction horizon.
    label_len : int, optional
        Conditioning length (unused for ARCH/GARCH).
    num_features : int, optional
        Number of input channels (ARCH/GARCH typically assume univariate input).
    random_state : int, default=42
        Random seed for reproducibility.
    device : str, optional
        Included for API compatibility; not used by statistical models.

    References
    ----------
    .. [1] Engle, R. F. (1982). *Autoregressive conditional heteroscedasticity with
           estimates of the variance of United Kingdom inflation.*  
           Econometrica, 987–1007.

    .. [2] Bollerslev, T. (1986). *Generalized autoregressive conditional
           heteroskedasticity.*  
           Journal of Econometrics, 31(3), 307–327.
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
        
        self.model_type = "garch"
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

