
from .statistical_base import StatisticalForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)


@register("holt")
class HoltForecaster(StatisticalForecaster):
    """
    Holt — double exponential smoothing with an additive trend.

    Overview:
        Extends simple exponential smoothing with a trend component (Holt's linear method,
        statsmodels ``Holt``). Suited to series with trend but no seasonality. Fitted per channel.

    Parameters
    ----------
    seq_len : int, default=96
        Length of the input (look-back) window.
    label_len : int, default=0
        Length of the decoder start-token segment; unused by models without a decoder.
    pred_len : int, default=96
        Forecast horizon.
    max_seq_len : int, default=2000
        Maximum history length given to the model, to bound fitting cost.
    num_features : int, optional
        Number of channels per series.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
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
    random_state : int, default=42
        Random seed for reproducibility.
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
        
        self.model_type = 'holt'
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.max_seq_len = max_seq_len
        self.num_features = num_features
        self.dataset_config = dataset_config if dataset_config is not None else {}
        self.freq = self.dataset_config.get("frequency", "Y")
        self.seasonal_period = self._calculate_seaonal_period(self.freq)
        logger.debug('%s %s', "Found seasonal period: ", self.seasonal_period)
        
        self.model_config = model_config if model_config is not None else {}
        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len)
        self.max_seq_len = max(self.max_seq_len, self.pred_len)
        
        self.min_seq_len = self.model_config.setdefault("min_seq_len", None)
        if self.min_seq_len:
            self.min_seq_len = max(self.min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len

        self._initialize_model()

        self.model = None
        self.model_fit = None
        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None