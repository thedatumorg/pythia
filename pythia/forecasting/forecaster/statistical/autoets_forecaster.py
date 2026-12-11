import numpy as np
from joblib import Parallel, delayed
from itertools import product
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from .statistical_base import StatisticalForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("autoets", "auto_ets")
class AutoETSForecaster(StatisticalForecaster):
    """
    AutoETS — Automatic Exponential Smoothing for time series forecasting.

    Overview:
        AutoETS automates the selection of the best Exponential Smoothing (ETS) model 
        by exploring various combinations of Error, Trend, and Seasonal components 
        (e.g., Additive, Multiplicative, or None). It fits multiple ETS models to 
        the data and selects the optimal one based on a specified information 
        criterion (such as AIC or BIC), balancing model complexity with goodness of fit.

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
        Configuration parameters for the AutoETS model. Supported keys include:
        - model : str
            Model identifier, e.g., "autoets".
        - aliases : list of str
            Alternative names, e.g., ["auto-ets", "auto_ets"].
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
        - n_jobs : int
            Number of parallel jobs to run for model selection.
        - information_criterion : str
            Criterion for model selection (e.g., "aic", "bic").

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
    .. [2] Seabold, S., & Perktold, J. (2010).
       "statsmodels: Econometric and statistical modeling with python."
       *Proceedings of the 9th Python in Science Conference*.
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
        
        self.model_type = 'autoets'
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
    
    def _fit_model(self, train_series, train_timestamp=None, prev_model_fit=None):
        # prev_model_fit (warm start passed by StatisticalForecaster) is not supported by this model and is ignored.
        """Helper method to fit the statistical model on given data."""

        # fix issue with 2+ dimensions on univaraite
        if self.num_features == 1:
            train_series = np.asarray(train_series, dtype=np.float64).reshape(-1,)
        assert np.isfinite(train_series).all(), "NaN/Inf in series"

        # code adapted from sktime:
        # https://github.com/sktime/sktime/blob/main/sktime/forecasting/ets.py
        error_range = ["add"]
        trend_range = ["add", None]
        damped_range = [True, False]

        def _iter(error_range, trend_range, damped_range):
            for error, trend, damped in product(
                error_range, trend_range, damped_range
            ):
                if trend is None and damped:
                    continue
                yield error, trend, damped
        
        if self.seasonal_period > 1:
            # check length of series to ensure we have enough data for seasonality
            if len(train_series) < 2 * self.seasonal_period:
                seasonal = None
                seasonal_period = None
            else:
                seasonal = "add"
                seasonal_period = self.seasonal_period
        else:
            seasonal = None
            seasonal_period = None

        logger.debug(f"Fitting AutoETS with error_range={error_range}, trend_range={trend_range}, damped_range={damped_range}, seasonal={seasonal}, seasonal_period={seasonal_period}")

        logger.debug("Fitting model on training data...")
        logger.debug(f"Input sequence length: {len(train_series)} | Prediction label length: {self.pred_len} | Seasonal period: {self.seasonal_period}")

        # Fit function
        def _fit(error, trend, damped):

            _forecaster: ETSModel = ETSModel(
                endog=train_series,
                error=error,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_period,
                damped_trend=damped,
                initialization_method=self.model_config["initialization_method"],
                initial_level=self.model_config["initial_level"],
                initial_trend=self.model_config["initial_trend"],
                initial_seasonal=self.model_config["initial_seasonal"],
                bounds=self.model_config["bounds"],
                dates=self.model_config["dates"],
                missing=self.model_config["missing"]
            )
            _fitted_forecaster = _forecaster.fit(disp=False)
            return _forecaster, _fitted_forecaster

        # Fit models
        self.n_jobs = self.model_config["n_jobs"]
        _fitted_results = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit)(error, trend, damped)
            for error, trend, damped in _iter(
                error_range, trend_range, damped_range
            )
        )

        # Store IC values for each model in a list
        # Ignore infinite likelihood models if ignore_inf_ic is True
        _ic_list = []
        for result in _fitted_results:
            ic = getattr(result[1], self.model_config["information_criterion"])
            if np.isinf(ic):
                _ic_list.append(np.nan)
            else:
                _ic_list.append(ic)

        # Get index of best model
        if np.all(np.isnan(_ic_list)):
            # fallback: pick the first model
            _index = 0
        else:
            _index = np.nanargmin(_ic_list)

        if self.verbose:
            logger.error(f"🔥AutoETS selected model: error={_fitted_results[_index][0].error}, "
                f"trend={_fitted_results[_index][0].trend}, "
                f"seasonal={_fitted_results[_index][0].seasonal}, "
                f"damped_trend={_fitted_results[_index][0].damped_trend} "
                f"with {_ic_list[_index]:.2f} "
                f"{self.model_config['information_criterion'].upper()}")

        # Update best model
        self._forecaster = _fitted_results[_index][0]
        self._fitted_forecaster = _fitted_results[_index][1]
        model = self._forecaster
        model_fit = self._fitted_forecaster
        return model, model_fit
        