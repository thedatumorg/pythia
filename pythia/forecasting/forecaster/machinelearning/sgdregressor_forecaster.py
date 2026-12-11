from sklearn.preprocessing import StandardScaler


from .sklearn_base import SklearnForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("sgdregressor", "sgd_regressor")
class SGDRegressorForecaster(SklearnForecaster):
    """
    SGD Regressor — linear model trained with stochastic gradient descent on lagged windows.

    Overview:
        Supports several losses and penalties (``sgd_loss``, ``sgd_penalty``) and scales to large
        training sets (scikit-learn ``SGDRegressor``). One estimator per channel.

    Parameters
    ----------
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - sgd_loss ["squared_error"]
        - sgd_penalty ["l2"]
        - sgd_alpha [1e-4]
        - sgd_max_iter [500]
        - sgd_tol [1e-3]
    dataset_config : dict, optional
        Dataset information, e.g. ``frequency`` (pandas offset alias used for the
        seasonal period and future timestamps). ``None`` is treated as ``{}``.
    inverse : bool, default=False
        Whether to inverse-transform normalised outputs back to the original scale.
    sampling : str, default="none"
        Sampling strategy for training windows.
    sampling_rate : float, default=1.0
        Fraction of training windows kept when a sampling strategy is used.
    use_direct_forecast : bool, default=True
        If True, predict the whole horizon at once (multi-output regression);
        otherwise forecast recursively one step at a time.
    verbose : bool, default=True
        Whether to log training and evaluation progress.
    random_state : int, default=42
        Random seed for reproducibility.
    seq_len : int
        Length of the input (look-back) window.
    label_len : int
        Length of the decoder start-token segment; unused by models without a decoder.
    pred_len : int
        Forecast horizon.
    num_features : int, optional
        Number of channels per series.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    """

    _tags = {"capability:multivariate": False}  # __init__ rejects num_features > 1


    def __init__(self,
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 use_direct_forecast=True,
                 verbose=True,
                 random_state=42,
                 seq_len=None,
                 label_len=None,
                 pred_len=None,
                 num_features=None,
                 device=None
                 ):
        
        self.model_type = "SGDRegressor"
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.num_features = num_features
        self.device = device

        if self.num_features > 1:
            raise ValueError(f"Currently only support univariate forecasting. Found {self.num_features} feature or channels.")
        
        self.use_direct_forecast = use_direct_forecast
        
        self.freq = self.dataset_config.setdefault("frequency", 't')

        # Default model configurations
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "ridge_alpha": 1.0,
            "lasso_alpha": 1.0,
            "elastic_alpha": 1.0,
            "elastic_l1": 0.5,
            "n_neighbors": 5,
            "C": 1.0,
            "epsilon": 0.1,
            "random_forest_n_estimators": 100,
            "random_forest_max_depth": None,
            "gradient_boost_n_estimators": 100,
            "learning_rate": 0.1,
            "extra_trees_n_estimators": 100,
            "adaboost_n_estimators": 50,
            "adaboost_learning_rate": 1.0,
            "xgb_n_estimators": 100,
            "xgb_max_depth": 6,
            "xgb_learning_rate": 0.1,
            "xgb_subsample": 0.8,
            "xgb_colsample_bytree": 0.8,
            "xgb_objective": 'reg:squarederror',
            "sgd_loss": "squared_error",
            "sgd_penalty": "l2",
            "sgd_alpha": 1e-4,
            "sgd_max_iter": 500,
            "sgd_tol": 1e-3,
        }, model_config)
        
        if self.verbose:
            logger.debug(f"Model type: {self.model_type}")
            logger.debug(f"Sequence length: {self.seq_len}, Horizon: {self.pred_len}")
            logger.debug(f"Direct forecasting: {self.use_direct_forecast}")
        
        self.scaler = None
        self.results = None
        self.historical_data = None
        self.X_scaler = StandardScaler()
        self.feature_names = None
        
        # Initialize model
        self.model = self._initialize_model()
    