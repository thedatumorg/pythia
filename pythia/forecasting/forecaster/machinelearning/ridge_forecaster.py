from sklearn.preprocessing import StandardScaler


from .sklearn_base import SklearnForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("ridge")
class RidgeForecaster(SklearnForecaster):
    """
    Ridge — Linear least squares with L2 regularization.

    Overview:
        Ridge regression addresses some of the problems of Ordinary Least Squares by 
        imposing a penalty on the size of the coefficients. The ridge coefficients 
        minimize a penalized residual sum of squares: the sum of squared errors 
        plus a regularization term multiplied by the square of the L2 norm of the 
        coefficient vector. This regularization shrinks coefficients toward zero, 
        reducing model variance and improving stability in the presence of collinearity.

    Parameters
    ----------
    model_config : dict, optional
        Configuration parameters for the Ridge model. Supported keys include:
        - model : str
            Model identifier, e.g., "Ridge".
        - ridge_alpha : float, default=1.0
            Regularization strength; must be a positive float. Larger values specify 
            stronger regularization. Corresponds to the `alpha` parameter in scikit-learn.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
        - frequency : str 
    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    use_direct_forecast : bool, default=True
        Whether to use a direct forecasting strategy (predicting all steps at once)
        or a recursive strategy.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.
    seq_len : int, optional
        Length of the input sequence.
    label_len : int, optional
        Length of the label sequence (included for interface compatibility).
    pred_len : int, optional
        Forecast horizon.
    num_features : int, optional
        Number of input features (channels). Currently only supports univariate (1).
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu").

    References
    ----------
    .. [1] Hoerl, A. E., & Kennard, R. W. (1970). "Ridge regression: Biased estimation 
       for nonorthogonal problems." Technometrics, 12(1), 55-67.
    .. [2] Scikit-learn documentation:
       https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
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
        
        self.model_type = "Ridge"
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
    