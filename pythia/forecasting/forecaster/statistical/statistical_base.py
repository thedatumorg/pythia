import gc
import inspect
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from ...data.data_utils import split_time
from ...models.NaiveModels import NaiveMean, NaiveSeasonal, NaiveDrift, NaiveMovingAverage
from ...data.dataset import StatisticalTimeSeriesDataset

from ..base import BaseForecaster

from ...utils.frame import long_to_wide, wide_to_long, detect_format
import logging

logger = logging.getLogger(__name__)

class StatisticalForecaster(BaseForecaster):
    """
    A unified forecaster for statistical time series models including:
    ['arima', 
    'autoarima', 
    'sarima', 
    'exponentialsmoothing', 
    'simpleexpsmoothing', 
    'theta', 
    'holtwinters',
    'holt',
    'arch',
    'garch',
    'autoregressive',
    'bats',
    'tbats',
    'naive_mean',
    'naive_seasonal',
    'naive_drift',
    'naive_moving_avg',
    'ets',
    'autoets',
    'adida',
    'croston',
    'imapa']
    
    This class provides a structured approach to:
    1. Initialize a specific statistical model type
    2. Train it on historical data
    3. Generate forecasts on test data using rolling forecasting
       with model updates when new data becomes available
    """

    _tags = {"family": "statistical"}  # statsmodels is a core dependency

    def __init__(self, 
                 model_type='arima',
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 max_seq_len=2000,
                 min_seq_len=None, 
                 random_state=42,
                 seq_len=None,
                 pred_len=None,
                 label_len=None,
                 num_features=None,
                 device=None):
        
        self.model_type = model_type.lower()
        logger.debug(f"The model type: {self.model_type}")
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
        # Frequency for model updates (default: update after every prediction)
        self.seasonal_period = self._calculate_seaonal_period(self.freq)

        logger.debug('%s %s', "Seasonal period: ", self.seasonal_period)
        self.model_config["seasonal_period"] = self.seasonal_period
        default_max_seq_len = self._calculate_max_seq_len(self.pred_len)
        self.max_seq_len = self.model_config.setdefault("max_seq_len", default_max_seq_len) # maximum input length to avoid too long sequence

        if isinstance(self.max_seq_len, float) or self.max_seq_len <= 5:
            # multiply factor if max_seq_len is given as a float between 0 and 1, or a small integer that doesn't make sense as an absolute length
            self.max_seq_len = int(self.pred_len * self.max_seq_len) 

        self.max_seq_len = max(self.max_seq_len, self.pred_len) # ensure max_seq_len is at least pred_len
        if min_seq_len:
            self.min_seq_len = max(min_seq_len, self.pred_len)
        else:
            self.min_seq_len = self.pred_len

        
        self._initialize_model()    
    
        self.model = None # will be one model or list of models (MTS case)
        self.model_fit = None # will be one model or list of models (MTS case)
        self.scaler = None
        self.results = None
        # Store the historical data for updating
        self.historical_data = None

    def _calculate_max_seq_len(self, pred_len):

        max_seq_len = 0
        if pred_len < 50:
            max_seq_len = pred_len * 10
        elif pred_len < 100:
            max_seq_len = pred_len * 5
        else:
            max_seq_len = pred_len * 2.5
        
        return int(min(max_seq_len, 1000))


    def _calculate_seaonal_period(self, freq):
        
        freq_upper = freq.upper()
        
        if freq_upper in ["H", "1H"]:
            seasonal_period = 24
        elif freq_upper in ["30MIN", "30T"]:
            seasonal_period = 48
        elif freq_upper in ["15MIN", "15T", "10MIN", "10T", "5MIN", "5T", "1MIN"]:
            seasonal_period = 12 # fall back to 12 for sub-hourly data to avoid too long seasonal period 
        elif freq_upper in ["D"]:
            seasonal_period = 7
        elif freq_upper in ["W", "W-FRI", "W-SUN", "W-MON"]:
            seasonal_period = 4
        elif freq_upper in ["MS", "M"]:
            seasonal_period = 12
        elif freq_upper in ["Q", "QS"]:
            seasonal_period = 4
        elif freq_upper in ["Y", "YS", "A", "AS"]:
            seasonal_period = 1
        else:
            seasonal_period = 1

        logger.debug('%s %s %s %s', "Detected frequency: ", freq, " | Set seasonal period to: ", seasonal_period)

        return seasonal_period

    
    def _initialize_model(self):

        valid_models = ['arima', 
                        'autoarima', 
                        'sarima', 
                        'exponentialsmoothing', 
                        'simpleexpsmoothing', 
                        'theta', 
                        'holtwinters',
                        'holt',
                        'arch',
                        'garch',
                        'autoregressive',
                        'bats',
                        'tbats',
                        'naive_mean',
                        'naive_seasonal',
                        'naive_drift',
                        'naive_moving_avg',
                        'ets',
                        'autoets',
                        'adida',
                        'croston',
                        'imapa']
        
        if self.model_type not in valid_models:
            raise ValueError(f"Unknown model type: {self.model_type}. Choose from {valid_models}")
        
        # Default model configurations
        if self.model_config is None:
            if self.model_type == 'arima':
                self.model_config = {
                    "order": (1, 1, 1)
                }
            elif self.model_type == 'autoarima':
                self.model_config = {
                    "start_p": 0, "start_q": 0,
                    "max_p": 5, "max_q": 5,
                    "d": None, "seasonal": False,
                    "information_criterion": "aic",
                    "trace": True if self.verbose else False,
                    "error_action": "ignore",
                    "stepwise": True
                }
            elif self.model_type == 'sarima':
                self.model_config = {
                    "order": (1, 1, 1),
                    "seasonal_order": (1, 1, 1, self.seasonal_period),
                    "enforce_stationarity": False,
                    "enforce_invertibility": False
                }
            elif self.model_type in ['exponentialsmoothing', 'holtwinters']:
                self.model_config = {
                    "trend": "add",
                    "seasonal": "add",
                    "seasonal_period": self.seasonal_period,
                    "damped_trend": False
                }
            elif self.model_type == 'holt':
                self.model_config = {
                    "exponential": False,
                    "damped_trend": False,
                    "initialization_method": "estimated"
                }
            elif self.model_type == 'simpleexpsmoothing':
                self.model_config = {
                    "smoothing_level": 0.6
                }
            elif self.model_type == 'theta':
                self.model_config = {
                    "period": 12
                }
            elif self.model_type in ['arch', 'garch', 'bats', 'tbats', 'naive_mean', 'naive_seasonal', 'naive_drift', 'naive_moving_avg']:
                self.model_config = {}
            elif self.model_type == 'autoregressive':
                self.model_config = {
                    "lags": 7, 
                    "trend": "c",
                    "seasonal": False,
                    "period": None
                }
            elif self.model_type == 'ets':
                self.model_config = {
                    "error": "add",
                    "seasonal": "add",
                    "seasonal_periods": self.seasonal_period,
                    "damped_trend": False, 
                    "initialization_method": 'estimated', 
                    "initial_level": None, 
                    "initial_trend": None, 
                    "initial_seasonal": None, 
                    "bounds": None, 
                    "dates": None, 
                    "freq": None, 
                    "missing": 'none'
                }
            elif self.model_type == 'autoets':
                self.model_config = {
                    "initialization_method": 'estimated', 
                    "initial_level": None, 
                    "initial_trend": None, 
                    "initial_seasonal": None, 
                    "bounds": None, 
                    "dates": None, 
                    "freq": None, 
                    "missing": 'none',
                    "n_jobs": 1,
                    "information_criterion": "aic"
                }
            elif self.model_type == 'adida' or self.model_type == 'croston' or self.model_type == 'imapa':
                self.model_config = {
                    "n_windows": 2,
                    "levels": [80, 95]
                }

        # Convert list to tuple for order parameters if needed
        if 'order' in self.model_config and isinstance(self.model_config['order'], list):
            self.model_config['order'] = tuple(self.model_config['order'])
        
        if 'seasonal_order' in self.model_config and isinstance(self.model_config['seasonal_order'], list):
            self.model_config['seasonal_order'] = tuple(self.model_config['seasonal_order'])
        
        
        # For seasonal models, ensure we have at least 2 seasonal cycles
        if self.model_type in ['exponentialsmoothing', 'holtwinters', 'sarima', 'ets', 'autoets']:

            self.min_seasonal_len = 2 * self.seasonal_period
            self.min_seq_len = max(self.min_seq_len, self.min_seasonal_len)

        if self.verbose:
            logger.debug(f"Model type: {self.model_type}")
            logger.debug(f"Horizon: {self.pred_len}")
            logger.debug(f"Model config: {self.model_config}")

        
        # initialize model to None, actual fitting will be done in _fit_model or _fit_model_channelwise
        self.model = None # will be one model or list of models (MTS case)
        self.model_fit = None # will be one model or list of models (MTS case)

        return

    def _fit_model(self, train_series, train_timestamp=None, prev_model_fit=None):
        """Fit one univariate statistical model on a 1D series."""

        train_series = np.asarray(train_series, dtype=np.float64)

        # _fit_model only supports one channel.
        if train_series.ndim == 2:
            if train_series.shape[1] != 1:
                raise ValueError(
                    f"_fit_model only supports one channel, got shape {train_series.shape}. "
                    "Use _fit_model_channelwise for multivariate input."
                )
            train_series = train_series[:, 0]
        else:
            train_series = train_series.reshape(-1,)

        assert np.isfinite(train_series).all(), "NaN/Inf in series"
        
        if self.model_type == 'arima':

            
            model = ARIMA(train_series, 
                          order=self.model_config.get("order", [1,1,1]))
            # model_fit = model.fit()
            model_fit = model.fit(
                method='statespace', 
                cov_type='none',
                low_memory=True,
                # This is where maxiter and other solver flags go:
                method_kwargs={'maxiter': 100} 
            )
            
        elif self.model_type == 'autoarima':
            # For AutoARIMA, we can update the existing model if available
            if prev_model_fit is not None and hasattr(prev_model_fit, 'update'):
                model_fit = prev_model_fit.update(
                    train_series,
                    maxiter=self.model_config.get("maxiter", 50)
                )
                model = model_fit
            else:
                import pmdarima as pm  # optional dependency, only needed for AutoARIMA

                model_fit = pm.auto_arima(
                    train_series,
                    start_p=self.model_config.get("start_p", 0),
                    start_q=self.model_config.get("start_q", 0),
                    max_p=self.model_config.get("max_p", 5),
                    max_q=self.model_config.get("max_q", 5),
                    d=self.model_config.get("d", None),
                    seasonal=self.model_config.get("seasonal", False),
                    information_criterion=self.model_config.get("information_criterion", "aic"),
                    trace=self.model_config.get("trace", False),
                    error_action=self.model_config.get("error_action", "ignore"),
                    stepwise=self.model_config.get("stepwise", True),
                    max_iter=self.model_config.get("maxiter", 50),
                    random_state=self.random_state
                )
                model = model_fit
            
        elif self.model_type == 'sarima':

            if len(train_series) < 2 * self.seasonal_period:
                # check if the series length is too short
                self.seasonal_period = 0
            
            if self.seasonal_period <= 1:
                seasonal_order = (0, 0, 0, 0)
            elif 'seasonal_order' in self.model_config:
                pdq = tuple(self.model_config['seasonal_order'][:3])
                seasonal_order = (*pdq, self.seasonal_period)
            else:
                seasonal_order = (0, 1, 0, self.seasonal_period)

            model = SARIMAX(
                train_series,
                order=self.model_config.get("order", (1, 1, 1)),
                seasonal_order=seasonal_order,
                enforce_stationarity=self.model_config.get("enforce_stationarity", False),
                enforce_invertibility=self.model_config.get("enforce_invertibility", False)
            )
            model_fit = model.fit(disp=False)
            
        elif self.model_type == 'exponentialsmoothing' or self.model_type == 'holtwinters':
            
            if len(train_series) < 2 * self.seasonal_period:
                # check if the series length is too short
                seasonal = None
                seasonal_period = None
            elif self.seasonal_period > 1:
                seasonal = "add"
                seasonal_period = self.seasonal_period
            else:
                seasonal = None
                seasonal_period = None

            if self.model_config.get("trend") not in ["add", "mul"]:
                self.model_config["trend"] = None
            
            if self.model_config.get("trend") is None:
                self.model_config["damped_trend"] = False
            model = ExponentialSmoothing(
                train_series,
                trend=self.model_config.get("trend", "add"),
                seasonal=seasonal,
                seasonal_periods=seasonal_period,
                damped_trend=self.model_config.get("damped_trend", False)
            )
            model_fit = model.fit()
        
        elif self.model_type == 'holt':
            model = Holt(
                train_series,
                exponential=self.model_config.get("exponential", False),
                damped_trend=self.model_config.get("damped_trend", False),
                initialization_method=self.model_config.get("initialization_method", "estimated")
            )
            model_fit = model.fit(
                smoothing_level=self.model_config.get("smoothing_level", None),
                smoothing_trend=self.model_config.get("smoothing_trend", None),
                optimized=self.model_config.get("optimized", True)
            )    
        elif self.model_type == 'simpleexpsmoothing':
            # "legacy-heuristic" is what statsmodels < 0.15 used for the default (None)
            model = SimpleExpSmoothing(
                train_series,
                initialization_method=self.model_config.get("initialization_method", "legacy-heuristic"))
            model_fit = model.fit(
                smoothing_level=self.model_config.get("smoothing_level", 0.6)
            )
            
        elif self.model_type == 'theta':
            
            if self.model_config.get("period") is None and self.seasonal_period > 1:
                self.model_config["period"] = self.seasonal_period

            logger.debug('%s %s', "Fitting Theta model with period: ", self.model_config.get("period", 12))
            model = ThetaModel(
                train_series,
                period=self.model_config.get("period", 12)
            )
            model_fit = model.fit()
        elif self.model_type == 'arch':
            from ...models.volatility import ARCH
            model = ARCH()
            model_fit = model.fit(train_series)
        elif self.model_type == 'garch':
            from ...models.volatility import GARCH
            model = GARCH()
            model_fit = model.fit(train_series)
        elif self.model_type == 'autoregressive':
            ts_length = len(train_series)
            
            # 1. Determine seasonality FIRST (it heavily consumes degrees of freedom)
            # Ensure safe fallback if self.seasonal_period is missing or invalid
            seasonal_period = getattr(self, "seasonal_period", 1)
            
            if ts_length < 2 * seasonal_period or seasonal_period <= 1:
                seasonal = False
                period_arg = None
                num_seasonal_params = 0
            else:
                seasonal = True
                period_arg = seasonal_period
                # Seasonal dummies consume (period - 1) degrees of freedom
                num_seasonal_params = seasonal_period - 1

            # 2. Estimate trend parameters
            # 'n' = 0, 'c' = 1, 't' = 1, 'ct' = 2
            trend_type = self.model_config.get("trend", "c")
            num_trend_params = len(trend_type) if trend_type != 'n' else 0

            # 3. Calculate max safe lags dynamically
            # Equation: Effective_Data > Parameters
            # (ts_length - lags) > (lags + num_trend_params + num_seasonal_params)
            # ts_length > 2 * lags + num_trend_params + num_seasonal_params
            available_dof = ts_length - num_trend_params - num_seasonal_params - 2
            
            if available_dof < 2:
                # Extreme edge case: practically no data left, fallback to 1 lag
                max_safe_lags = 1 
            else:
                max_safe_lags = available_dof // 2

            # 4. Cap the actual lags
            actual_lags = self.model_config.get('lags', 7)
            
            if isinstance(actual_lags, int) and actual_lags > max_safe_lags:
                logger.warning(f"⚠️ [Warning] Sequence too short (len={ts_length}, period={period_arg}) for lags={actual_lags}.")
                logger.debug(f"📉 Auto-reducing lags to {max_safe_lags} to prevent Degrees of Freedom collapse.")
                actual_lags = max_safe_lags
            
            # Handle the case where the user provided a list of specific lags (e.g., [1, 7, 14])
            elif isinstance(actual_lags, list):
                valid_lags = [lag for lag in actual_lags if lag <= max_safe_lags]
                if len(valid_lags) < len(actual_lags):
                    logger.warning(f"⚠️ [Warning] Filtered lags list {actual_lags} for len={ts_length}. Using {valid_lags if valid_lags else [max_safe_lags]}.")
                    actual_lags = valid_lags if valid_lags else [max_safe_lags]

            # 5. Initialize and fit the model
            model = AutoReg(
                train_series,
                lags=actual_lags, 
                trend=trend_type, 
                seasonal=seasonal, 
                period=period_arg
            )
            model_fit = model.fit()
        
        elif self.model_type == 'bats':
            from ...models.BATS import BATS  # optional dependency, imported only for this model
            model = BATS()
            model_fit = model.fit(train_series)

        elif self.model_type == 'tbats':

            from ...models.TBATS import TBATS  # optional dependency, imported only for this model
            model = TBATS()
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_mean':
            model = NaiveMean()
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_seasonal':
            model = NaiveSeasonal(K=self.model_config.get("K",12))
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_drift':
            model = NaiveDrift()
            model_fit = model.fit(train_series)
        elif self.model_type == 'naive_moving_avg':
            model = NaiveMovingAverage(input_chunk_length=self.model_config.get("input_chunk_length", 12))
            model_fit = model.fit(train_series)
        elif self.model_type == 'ets':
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

            model = ETSModel(
                endog=train_series,
                error=self.model_config["error"],
                trend=self.model_config["trend"],
                seasonal=seasonal,
                seasonal_periods=seasonal_period,
                damped_trend=self.model_config["damped_trend"],
                initialization_method=self.model_config["initialization_method"],
                initial_level=self.model_config["initial_level"],
                initial_trend=self.model_config["initial_trend"],
                initial_seasonal=self.model_config["initial_seasonal"],
                bounds=self.model_config["bounds"],
                dates=self.model_config["dates"],
                missing=self.model_config["missing"]
            )
            model_fit = model.fit(disp=False)
            
        elif self.model_type == 'adida':
            
            from ...models.intermittent import ADIDA
            model = ADIDA()
            model_fit = model.fit(train_series)
        elif self.model_type == 'croston':
            from ...models.intermittent import Croston
            model = Croston()
            model_fit = model.fit(train_series)
        elif self.model_type == 'imapa':
            from ...models.intermittent import IMAPA
            model = IMAPA()
            model_fit = model.fit(train_series)

        return model, model_fit
    
    def _fit_model_channelwise(self, train_series, train_timestamp=None, use_prev_fit=True):
        """
        Fit statistical model(s) for univariate or multivariate time series.

        This wrapper dispatches fitting based on the input dimensionality:
        - UTS: fit a single model on one 1D series.
        - MTS: fit one independent univariate model per channel.

        Parameters
        ----------
        train_series : np.ndarray
            Historical input series. Supported shapes:
            - (n_timesteps,) for UTS
            - (n_timesteps, 1) for single-channel UTS
            - (n_timesteps, n_channels) for MTS

        train_timestamp : optional
            Historical timestamps aligned with ``train_series``. The current
            statistical models mostly do not use this directly, but it is kept
            for interface consistency and future extensions.

        Returns
        -------
        model : object or list
            A single model object for UTS, or a list of model objects for MTS.

        model_fit : object or list
            A single fitted model for UTS, or a list of fitted models for MTS.
            For MTS, ``model_fit[c]`` corresponds to channel ``c``.
        """
        train_series = np.asarray(train_series, dtype=np.float64)

        # UTS case: 1D array or 2D array with one channel
        if train_series.ndim == 1:
            prev_fit = self.model_fit if not isinstance(self.model_fit, list) else None
            self.is_channelwise = False
            self.n_channels = 1
            return self._fit_model(train_series, train_timestamp, prev_model_fit=prev_fit)

        if train_series.ndim == 2 and train_series.shape[1] == 1:
            prev_fit = self.model_fit if not isinstance(self.model_fit, list) else None
            self.is_channelwise = False
            self.n_channels = 1
            return self._fit_model(train_series[:, 0], train_timestamp, prev_model_fit=prev_fit)

        if train_series.ndim != 2:
            raise ValueError(f"Expected 1D or 2D train_series, got shape {train_series.shape}")

        # MTS case: fit separate model for each channel
        n_channels = train_series.shape[1]
        self.is_channelwise = True
        self.n_channels = n_channels

        prev_fits = self.model_fit if isinstance(self.model_fit, list) else [None] * n_channels

        models = []
        model_fits = []

        for c in range(n_channels):
            y_c = train_series[:, c]
            prev_fit_c = prev_fits[c] if c < len(prev_fits) else None

            model_c, fit_c = self._fit_model(
                y_c,
                train_timestamp,
                prev_model_fit=prev_fit_c
            )
            # print(f"----> Fit channel {c}: y_c: {y_c[:5]} | model: {model_c} | fit model: {fit_c}")


            models.append(model_c)
            model_fits.append(fit_c)

        return models, model_fits
    
    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        """Fit the model given the training data (pd.DataFrame)"""
        try:

            self.norm = norm
            logger.debug("Reading data for dataset: {}".format(self.dataset_config.get('dataset')))

            if detect_format(data_df) == "wide":
                data_df = wide_to_long(data_df) # transform to long table
                logger.debug("Transform wide table to long table.")
            
            # split and prepare the training and validation data
            # statistical model dont need to train seperately for validation
            train_data, train_val_data, val_split_time_index = split_time(data_df, ratio=val_ratio, seq_len=None)
            
            if len(train_val_data) < val_split_time_index + self.pred_len:

                logger.debug(f"val ratio: {val_ratio}, {train_val_data.shape}, {val_split_time_index}, {self.pred_len}")
                raise ValueError("Not enough data for training.")
            
            logger.debug("---- start preparing training data")
            train_set = StatisticalTimeSeriesDataset(
                data_df=train_data,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                rolling_start_index=0,
                norm=self.norm
            )

            temp1, temp2, fcts_train, self.scaler = train_set.get_data()
            del train_set, fcts_train, temp1, temp2 # free memory
            gc.collect()


            logger.debug("---- finished preparing training data (also freed memory for training data and sets)")

            logger.debug("---- start preparing training val data")
            
            train_val_set = StatisticalTimeSeriesDataset(
                data_df=train_val_data,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                rolling_start_index=val_split_time_index,
                sampling=self.sampling,
                sampling_rate=self.sampling_rate,
                max_seq_len=self.max_seq_len,
                scaler=self.scaler,
                norm=self.norm
            )
            
            X_train_val, y_train_val, fcts_train_val, _ = train_val_set.get_data()
            logger.debug("---- finished preparing training val data")
            
            if self.verbose:
                logger.debug(f"Train+Val data shape: {train_val_data.shape} | Number of input seq: {len(X_train_val)} | Prediction Label: {y_train_val.shape}")
            
            # Fit the appropriate statistical model with the last observed sequence in the training+validation set

            last_observed_seq = np.array(X_train_val[-1], dtype=float) # shape: (seq_len, n_channel)
            
            logger.debug(f"last observed seq shape: {last_observed_seq.shape}")

            if hasattr(self, "max_seq_len"):
                x_seq_len_new = min(len(last_observed_seq), self.max_seq_len)
                last_observed_seq_update_len = last_observed_seq[-x_seq_len_new:]
            else:
                self.max_seq_len = self.pred_len * 2 # default max seq len to avoid too long sequence
                x_seq_len_new = min(len(last_observed_seq), self.max_seq_len)
                last_observed_seq_update_len = last_observed_seq[-x_seq_len_new:]
            last_observed_fcsts_timestamp = fcts_train_val[-1][-x_seq_len_new:]
            self.historical_data_len = len(train_val_set.data_scaled)
            logger.debug(f"last observed seq update len shape: {last_observed_seq_update_len.shape}")

            del train_val_set 
            del X_train_val, y_train_val, fcts_train_val, _ 
            gc.collect()
            logger.debug("Freed memory for training+validation data.")

            # self.model, self.model_fit = self._fit_model(last_observed_seq_update_len, fcts_train_val[-1][-x_seq_len_new:])
            self.model, self.model_fit = self._fit_model_channelwise(
                last_observed_seq_update_len,
                last_observed_fcsts_timestamp
            )
            logger.debug("Model fitting completed. ")

            # # validation loss with rolling (#TODO future implementation)

            return self
            
        except Exception as e:
            logger.error(f"Error during model fitting: {e}")
            import traceback
            traceback.print_exc()
            raise


    
    def _prepare_future_date(self, df_sid, pred_len):
        """Fetch the future date give dataframe from each sid."""

        date_sid = pd.to_datetime(df_sid['date'].drop_duplicates())

        last_date = date_sid.max()
        freq = pd.infer_freq(date_sid)

        if freq is None:
            raise ValueError("Cannot infer frequency from date_sid. Please provide one explicitly.")

        future_dates = pd.date_range(
            start=last_date + pd.tseries.frequencies.to_offset(freq),
            periods=pred_len,
            freq=freq
        ).to_list()

        return future_dates


    def predict(self, 
                context_df, 
                return_type="dataframe"
                ):
        """
        Generate predictions based on context data (historical data) using statistical models.
        Ensures consistent handling for all model types.
        """

        try:
            
            self._prepare_test_data(context_df)
            
            preds = []
            trues = []
            q_preds = []  # (H, C, Q) per window, with quantiles=[...]

            for i, (x_seq, y_true, x_timestamp) in enumerate(zip(self.X_test, self.y_test, self.fcts_test)):
                # Extract current sequence - using batch_size=1
                
                x_seq_len_new = min(len(x_seq), self.max_seq_len)
                x_seq = x_seq[-x_seq_len_new:]
                x_timestamp = x_timestamp[-x_seq_len_new:]

                if len(x_seq) < self.min_seq_len:

                    raise ValueError(f"Not enough input sequence data for training (at least minimum sequence length={self.min_seq_len})")

                x_seq = np.array(x_seq, dtype=float)
                
                # Fit the model on the current sequence (or update existing model if supported)
                self.model, self.model_fit = self._fit_model_channelwise(
                    train_series=x_seq,
                    train_timestamp=x_timestamp
                )

                # Generate prediction for the current sequence
                y_pred = self._predict_model_channelwise(
                    x_data=x_seq,
                    x_timestamp=x_timestamp,
                    model_fits=self.model_fit
                )
                if self.quantiles:
                    q_preds.append(self._predict_model_channelwise_quantiles(x_seq, x_timestamp, self.model_fit))
                
                # Store predictions and truths
                preds.append(y_pred)
                trues.append(y_true)

                if self.verbose:
                    logger.debug(f"Model input shape: {x_seq.shape}, model output shape: {y_true.shape}")

                
            # Stack all predictions and true values
            if preds:
                preds = np.stack(preds, axis=0)
                trues = np.stack(trues, axis=0)
            else:
                logger.debug("No predictions were generated")
                preds = np.array([])
                trues = np.array([])
            
            # Inverse transform if needed
            # predict() feeds raw data (_prepare_test_data uses norm=False), so outputs are already on
            # the original scale; inverse-transforming them would rescale them a second time
            inputs_normalized = False
            if inputs_normalized and self.scaler and self.inverse and preds.size > 0:
                shape = preds.shape
                # the scaler is fitted per channel: inverse-transform rows of shape (n_channels,)
                preds = self.scaler.inverse_transform(preds.reshape(-1, shape[-1])).reshape(shape)
                trues = self.scaler.inverse_transform(trues.reshape(-1, shape[-1])).reshape(shape)
            
            # quantile forecasts: on the original scale already (predict() feeds raw data)
            q_arr = np.stack(q_preds, axis=0).astype(np.float32) if q_preds else None

            # return array or dataframe
            return_type = return_type.lower()
            if return_type == "array":
                return (preds.astype(float), q_arr) if q_arr is not None else preds.astype(float)
            
            elif return_type == "dataframe":

                # prepare prediction df based on previously generated future_df
                future_df_pred = self.future_df_all.copy()
                future_df_pred['data'] = preds.flatten()
                future_long = future_df_pred
                future_df_pred = long_to_wide(future_df_pred)
                if q_arr is not None:
                    future_df_pred = self._with_quantile_columns(future_df_pred, future_long, q_arr)

                return future_df_pred
            
            else:
                assert return_type in ["array", "dataframe"]

        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _predict_model(self, x_data, x_timestamp=None, model_fit=None):
        """Predict one univariate series with one fitted model.

        Returns
        -------
        y_pred : np.ndarray
            Shape: (pred_len,)
        """

        if model_fit is None:
            model_fit = self.model_fit

        x_data = np.asarray(x_data, dtype=float).reshape(-1,)

        # Make forecast using current fitted model
        if self.model_type == 'autoarima':
            y_pred = model_fit.predict(n_periods=self.pred_len)

        elif self.model_type in ['arima', 'sarima']:
            y_pred = model_fit.forecast(steps=self.pred_len)

        elif self.model_type == 'arch' or self.model_type == 'garch':
            y_pred = model_fit.forecast(x_data, self.pred_len)

        elif self.model_type == 'autoregressive' or self.model_type == 'bats' or self.model_type == 'tbats':
            y_pred = model_fit.forecast(steps=self.pred_len)

        elif self.model_type == "naive_mean":
            y_pred = model_fit.predict(self.pred_len)

        elif self.model_type == "naive_seasonal":
            y_pred = model_fit.predict(self.pred_len)

        elif self.model_type == "naive_drift":
            y_pred = model_fit.predict(self.pred_len)

        elif self.model_type == "naive_moving_avg":
            y_pred = model_fit.predict(self.pred_len)

        elif self.model_type in ["kalman", "kalmanfilter", "kalman_filter"]:
            y_pred = model_fit.predict(self.pred_len)

        elif self.model_type == 'adida' or self.model_type == 'croston' or self.model_type == 'imapa':
            y_pred = model_fit.predict(self.pred_len)

        elif self.model_type == 'holt':
            y_pred = model_fit.forecast(self.pred_len)

        else:
            y_pred = model_fit.forecast(self.pred_len)

        # Convert to numpy array if needed
        if isinstance(y_pred, (pd.Series, pd.DataFrame)):
            y_pred = y_pred.values

        y_pred = np.asarray(y_pred, dtype=float).reshape(self.pred_len,)

        return y_pred

    def _predict_model_channelwise(self, x_data, x_timestamp=None, model_fits=None):
        """Predict for UTS/MTS using fitted statistical model(s).

        Parameters
        ----------
        x_data : np.ndarray
            Input history. Shape can be:
            - (seq_len,) for UTS
            - (seq_len, 1) for single-channel UTS
            - (seq_len, n_channels) for MTS

        x_timestamp : optional
            Historical timestamps aligned with x_data.

        model_fits : fitted model or list of fitted models, optional
            If None, use self.model_fit. For MTS, this should be a list with one
            fitted model per channel.

        Returns
        -------
        y_pred : np.ndarray
            Shape: (pred_len, n_channels)
        """
        x_data = np.asarray(x_data, dtype=float)

        if model_fits is None:
            model_fits = self.model_fit

        # UTS: shape (T,)
        if x_data.ndim == 1:
            pred = self._predict_model(
                x_data,
                x_timestamp=x_timestamp,
                model_fit=model_fits
            )
            return pred.reshape(self.pred_len, 1)

        if x_data.ndim != 2:
            raise ValueError(f"Expected 1D or 2D x_data, got shape {x_data.shape}")

        n_channels = x_data.shape[1]

        # Single-channel UTS: shape (T, 1)
        if n_channels == 1:
            pred = self._predict_model(
                x_data[:, 0],
                x_timestamp=x_timestamp,
                model_fit=model_fits
            )
            return pred.reshape(self.pred_len, 1)

        # MTS: one fitted model per channel
        if not isinstance(model_fits, list):
            raise ValueError(
                f"Expected model_fits to be a list for MTS prediction, "
                f"but got {type(model_fits)}."
            )

        if len(model_fits) != n_channels:
            raise ValueError(
                f"Number of fitted models ({len(model_fits)}) does not match "
                f"number of channels ({n_channels})."
            )

        preds = []
        for c in range(n_channels):
            pred_c = self._predict_model(
                x_data[:, c],
                x_timestamp=x_timestamp,
                model_fit=model_fits[c]
            )
            preds.append(pred_c)
            # print(f"----> Predicted channel {c}: x_data: {x_data[:, c][:5]} | pred: {pred_c[:5]} | model: {model_fits[c]}")

        return np.stack(preds, axis=-1)  # (pred_len, n_channels)

    # -------------------------
    # quantile forecasts (capability:probabilistic)
    # -------------------------
    def _quantiles_from_intervals(self, interval_fn):
        """Quantiles from central prediction intervals: ``interval_fn(alpha)`` returns the (lower, upper)
        bounds of the 1 - alpha interval. Level q < 0.5 is the lower bound of the interval with
        alpha = 2q, q > 0.5 the upper bound of alpha = 2(1 - q); q = 0.5 the zero-width interval."""
        out = []
        for q in self.quantiles:
            # q = 0.5: a (numerically) zero-width interval, i.e. the forecast median (some APIs reject alpha = 1)
            lower, upper = interval_fn(min(2 * min(q, 1 - q), 1 - 1e-9))
            out.append(np.asarray(lower if q < 0.5 else upper, dtype=float))
        return np.stack(out, axis=-1)

    def _quantiles_from_gaussian(self, mean, std):
        """Quantiles of N(mean, std^2), per horizon step."""
        from scipy.stats import norm
        z = norm.ppf(np.asarray(self.quantiles, dtype=float))
        return np.asarray(mean, dtype=float)[..., None] + np.asarray(std, dtype=float)[..., None] * z

    def _simulation_repetitions(self):
        return int(self.model_config.get("simulation_repetitions", 100))

    def _naive_forecast_std(self, x_data):
        """Forecast standard deviation per horizon step of the naive baselines (Gaussian prediction
        intervals, Hyndman & Athanasopoulos, FPP3 5.5), from the residuals of the input window."""
        x = np.asarray(x_data, dtype=float).reshape(-1)
        T, h = len(x), np.arange(1, self.pred_len + 1)
        if self.model_type == "naive_mean":
            sigma = np.std(x, ddof=1) if T > 1 else 0.0
            std = np.full(self.pred_len, sigma * np.sqrt(1 + 1 / T))
        elif self.model_type == "naive_drift":
            d = np.diff(x)
            sigma = np.std(d - d.mean(), ddof=1) if len(d) > 1 else 0.0
            std = sigma * np.sqrt(h * (1 + h / T))
        elif self.model_type == "naive_seasonal":
            m = int(self.model_config.get("K", 12))
            e = x[m:] - x[:-m] if T > m else np.diff(x)
            sigma = np.sqrt(np.mean(e ** 2)) if len(e) else 0.0
            std = sigma * np.sqrt(np.floor((h - 1) / m) + 1)
        elif self.model_type == "naive_moving_avg":
            # flat forecast = mean of the last n values: one-step errors of that rule over the window
            n = int(self.model_config.get("input_chunk_length", 12))
            e = np.array([x[t] - x[t - n:t].mean() for t in range(n, T)]) if T > n else np.diff(x)
            sigma = np.sqrt(np.mean(e ** 2)) if len(e) else 0.0
            std = np.full(self.pred_len, sigma)
        else:
            raise NotImplementedError(self.model_type)
        return std

    def _predict_model_quantiles(self, x_data, x_timestamp=None, model_fit=None):
        """Quantile forecasts of one univariate series with one fitted model: shape (pred_len, Q).

        Called after ``_predict_model`` (whose point forecast it leaves unchanged); simulation uses
        its own random state, so the global random stream is not touched.
        """
        if model_fit is None:
            model_fit = self.model_fit
        H = self.pred_len
        x_data = np.asarray(x_data, dtype=float).reshape(-1)

        if self.model_type == "arima":
            # fitted with low_memory=True, which keeps no forecast variance: rerun the filter with the fitted parameters
            full = model_fit.model.filter(model_fit.params)
            q = self._quantiles_from_intervals(lambda a: np.asarray(full.get_forecast(H).conf_int(alpha=a)).T)
        elif self.model_type == "sarima":
            q = self._quantiles_from_intervals(lambda a: np.asarray(model_fit.get_forecast(H).conf_int(alpha=a)).T)
        elif self.model_type == "autoarima":
            q = self._quantiles_from_intervals(
                lambda a: np.asarray(model_fit.predict(n_periods=H, return_conf_int=True, alpha=a)[1]).T)
        elif self.model_type == "autoregressive":
            n = len(model_fit.model.endog)
            q = self._quantiles_from_intervals(
                lambda a: np.asarray(model_fit.get_prediction(start=n, end=n + H - 1).conf_int(alpha=a)).T)
        elif self.model_type == "theta":
            q = self._quantiles_from_intervals(lambda a: model_fit.prediction_intervals(H, alpha=a).to_numpy().T)
        elif self.model_type in ("bats", "tbats"):
            def bounds(a):
                ci = model_fit.forecast(steps=H, confidence_level=1 - a)[1]
                return ci["lower_bound"], ci["upper_bound"]
            q = self._quantiles_from_intervals(bounds)
        elif self.model_type in ("ets", "autoets", "exponentialsmoothing", "holtwinters", "holt", "simpleexpsmoothing"):
            # simulated future paths (ETS: statsmodels' get_prediction fails on array input)
            # statsmodels 0.15 renamed simulate(random_state=...) to rng=...
            seed = "rng" if "rng" in inspect.signature(model_fit.simulate).parameters else "random_state"
            paths = model_fit.simulate(H, anchor="end", repetitions=self._simulation_repetitions(),
                                       **{seed: self.random_state})
            q = self._quantiles_from_samples(np.asarray(paths).reshape(H, -1), axis=1)
        elif self.model_type in ("kalman", "kalmanfilter", "kalman_filter"):
            q = self._quantiles_from_gaussian(model_fit.predict(H), np.sqrt(model_fit.predict_variance(H)))
        elif self.model_type in ("naive_mean", "naive_drift", "naive_seasonal", "naive_moving_avg"):
            q = self._quantiles_from_gaussian(model_fit.predict(H).reshape(H), self._naive_forecast_std(x_data))
        else:
            raise NotImplementedError(f"{self.model_type} has no quantile forecasts")
        return np.sort(np.asarray(q, dtype=float).reshape(H, len(self.quantiles)), axis=-1)

    def _predict_model_channelwise_quantiles(self, x_data, x_timestamp=None, model_fits=None):
        """Quantile forecasts for UTS / MTS (one model per channel): shape (pred_len, n_channels, Q)."""
        x_data = np.asarray(x_data, dtype=float)
        if model_fits is None:
            model_fits = self.model_fit
        if x_data.ndim == 1:
            x_data = x_data[:, None]
        if x_data.shape[1] == 1:
            return self._predict_model_quantiles(x_data[:, 0], x_timestamp, model_fits)[:, None, :]
        return np.stack([self._predict_model_quantiles(x_data[:, c], x_timestamp, model_fits[c])
                         for c in range(x_data.shape[1])], axis=1)

    def _inverse_quantiles_if(self, q_arr, inverted):
        """(N, H, C, Q) back to the original scale when the point forecasts were inverse-transformed."""
        if not inverted or q_arr.size == 0:
            return q_arr
        N, H, C, Q = q_arr.shape
        out = np.empty_like(q_arr)
        for k in range(Q):
            out[..., k] = self.scaler.inverse_transform(q_arr[..., k].reshape(-1, C)).reshape(N, H, C)
        return out

    def _prepare_test_data(self, data_df):

        """Prepare test data for inference (non_rolling)"""

        # Sanity Check
        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df) # transform to long table
            logger.debug("Transform wide table to long table.")

        # only support sinle series
        if len(ids) > 1:
            raise ValueError(f"Only single series (id) is supported. Found {len(ids)} ids.")
        
        # generate dummy future data, with horizon length
        df_sid = data_df.copy()

        # get the future date df (dummy)
        future_dates = self._prepare_future_date(df_sid, self.pred_len)

        # datasets pivot channels into sorted columns, so predictions come out in sorted
        # channel order; the future frame must use the same order.
        col_order = sorted(df_sid["cols"].drop_duplicates().tolist())

        future_df_sid = pd.DataFrame({
                "id":   df_sid["id"].iloc[0],
                "date": np.repeat(future_dates, len(col_order)),
                "cols": np.tile(col_order, len(future_dates)),
                "data": np.nan,
            })
        
        self.future_df_all = future_df_sid.copy()

        # append and sort (id, date, cols) for data preprocessing
        df_sid_ext = (
                pd.concat([df_sid, future_df_sid], ignore_index=True)
                .sort_values(["id", "date", "cols"], kind="stable")
                .reset_index(drop=True)
            )

        # use all data as history: the forecast origin is the number of time steps
        # (len(data_df) counts long-format rows = time steps x channels, wrong for MTS)
        rolling_start_index = df_sid["date"].nunique()

        test_set = StatisticalTimeSeriesDataset(
            data_df=df_sid_ext,
            seq_length=self.seq_len,
            pred_length=self.pred_len,
            rolling_start_index=rolling_start_index,
            sampling="none", # using rollingstrategy below
            sampling_rate=1.0,
            scaler=self.scaler,
            norm=False
        )
        
        X_test, y_test, fcts_test, _ = test_set.get_data()

        assert len(X_test) == len(y_test) 
        assert len(y_test) == len(fcts_test)

        if len(X_test) > 1:
            raise ValueError(f"Only support single series prediction with non-rolling strategy. Found {len(X_test)} rolling windows")

        self.X_test, self.y_test, self.fcts_test = X_test, y_test, fcts_test

        if self.verbose:
            logger.debug(f"Generated test data: x_test: {self.X_test[0].shape} | y_test: {self.y_test[0].shape} | from extended dataframe: {df_sid_ext.shape}")

        return self

    def _prepare_test_data_rolling(self, data_df, rolling_start_index):

        # accept wide input like the other families (StatisticalTimeSeriesDataset expects long format)
        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")

        logger.debug(f"data_df shape: {data_df.shape} | rolling_start_index: {rolling_start_index}")

        test_set = StatisticalTimeSeriesDataset(
            data_df=data_df,
            seq_length=self.seq_len,
            pred_length=self.pred_len,
            rolling_start_index=rolling_start_index,
            sampling="none", # using rollingstrategy below
            sampling_rate=1.0,
            max_seq_len=self.max_seq_len,
            scaler=self.scaler,
            norm=self.norm
        )
        
        X_test, y_test, fcts_test, _ = test_set.get_data()

        # Apply rolling sampler for each series (if provided)
        if getattr(self, "rolling_strategy", None) is not None:
            X_test = self.rolling_strategy.sample(X_test)
            y_test = self.rolling_strategy.sample(y_test)
            fcts_test = self.rolling_strategy.sample(fcts_test)

        self.X_test, self.y_test, self.fcts_test = X_test, y_test, fcts_test

         # free memory
        del test_set, X_test, y_test, fcts_test, _
        gc.collect()

        return self


    def rolling_predict(self, 
                        data_df, 
                        rolling_strategy=None,
                        norm=None,
                        return_type="array", 
                        rolling_start_index=None
                        ):

        """
        Generate predictions on test data using statistical models with rolling approach.
        Ensures consistent handling for all model types.
        """
        
        # load rolling (sampling) strategy
        self.rolling_strategy = rolling_strategy
        self.norm = norm

        try:

            logger.debug("Start rolling prediction...")
            
            if rolling_start_index is None:
            
                if hasattr(self, 'historical_data_len'):
                    rolling_start_index = self.historical_data_len
                    logger.debug('%s %s', "Rolling start: ", self.historical_data_len)
                else:
                    rolling_start_index = int(data_df['date'].nunique() * 0.5)

            self.rolling_start_index = rolling_start_index

            self._prepare_test_data_rolling(data_df, 
                                    self.rolling_start_index)
            
            if self.verbose:
                logger.debug(f"Rolling data shape: X_test: ({len(self.X_test)}, ...), y_test: {self.y_test.shape}")
                logger.debug(f"Sequence length from {len(self.X_test[0])} to {len(self.X_test[-1])}")
                logger.debug(f"All Data length: {data_df['date'].nunique()} | Roling start: {rolling_start_index} | Horizon: {self.pred_len}")
            
            preds = []
            trues = []
            q_preds = []  # (H, C, Q) per window, with quantiles=[...]

            for i, (x_seq, y_true, x_timestamp) in enumerate(zip(self.X_test, self.y_test, self.fcts_test)):
                # Extract current sequence - using batch_size=1
                
                # check input sequence
                x_seq_len_new = min(len(x_seq), self.max_seq_len)
                x_seq = x_seq[-x_seq_len_new:]
                x_seq = np.array(x_seq, dtype=float)
                x_timestamp = x_timestamp[-x_seq_len_new:]

                input_ts_len, n_channel = x_seq.shape

                if len(x_seq) < self.min_seq_len:
                    raise ValueError(f"Not enough input sequence data for training (at least minimum sequence length={self.min_seq_len})")


                # fit model
                self.model, self.model_fit = self._fit_model_channelwise(x_seq, x_timestamp)
                
                # predict from fitted model
                y_pred = self._predict_model_channelwise(
                    x_data=x_seq,
                    x_timestamp=x_timestamp,
                    model_fits=self.model_fit
                )
                if self.quantiles:
                    q_preds.append(self._predict_model_channelwise_quantiles(x_seq, x_timestamp, self.model_fit))

                if self.verbose:
                    if i % 25 == 0:
                        logger.debug(f"Rolling Iter {i} | Model input shape: {x_seq.shape}, model output shape: {y_pred.shape}, ground truth shape: {y_true.shape}")
                
                assert y_pred.shape == y_true.shape == (self.pred_len, n_channel), f"Expected shape {(self.pred_len, n_channel)}, got {y_pred.shape} (prediction) and {y_true.shape} (ground truth)"
                
                # Store predictions and truths
                preds.append(y_pred)
                trues.append(y_true)

                
            # Stack all predictions and true values
            if preds:
                preds = np.stack(preds, axis=0)
                trues = np.stack(trues, axis=0)
            else:
                logger.debug("No predictions were generated")
                preds = np.array([])
                trues = np.array([])

            # Inverse transform if needed
            # invert only when the inputs were normalised (rolling data uses norm=self.norm)
            inverted = bool(self.scaler and self.inverse and self.norm and preds.size > 0)
            if inverted:
                shape = preds.shape
                # the scaler is fitted per channel: inverse-transform rows of shape (n_channels,)
                preds = self.scaler.inverse_transform(preds.reshape(-1, shape[-1])).reshape(shape)
                trues = self.scaler.inverse_transform(trues.reshape(-1, shape[-1])).reshape(shape)
            if q_preds:
                self.last_quantile_preds_ = self._inverse_quantiles_if(
                    np.stack(q_preds, axis=0).astype(np.float32), inverted)
            

            if self.verbose and preds.size > 0:
                logger.debug(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")
            
            if return_type == "array":
                if q_preds:
                    return preds.astype(np.float32), trues.astype(np.float32), self.last_quantile_preds_
                return preds.astype(np.float32), trues.astype(np.float32)
            
            elif return_type == "dataframe":

                N, H, C = preds.shape
                if getattr(self, "feat_col_name", None) is None:
                    self.feat_col_name = data_df['cols'].unique()

                self.window_ids_test = data_df['id'].unique().tolist() * N # assume single series id

                P = np.transpose(preds, (0, 2, 1))  # (N, C, H) float32
                T = np.transpose(trues, (0, 2, 1))  # (N, C, H) float32

                fcts_test_list = [self.fcts_test[i][-1] for i in range(len(self.fcts_test))]

                pred_data = {"id": self.window_ids_test, "fct": pd.to_datetime(fcts_test_list)}
                true_data = {"id": self.window_ids_test, "fct": pd.to_datetime(fcts_test_list)}

                for j, name in enumerate(self.feat_col_name):
                    pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
                    true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

                pred_df = pd.DataFrame(pred_data)
                true_df = pd.DataFrame(true_data)

                return pred_df, true_df

            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

