from sklearn.preprocessing import StandardScaler


from .sklearn_base import SklearnForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("decisiontree", "decision-tree", "decision_tree")
class DecisionTreeForecaster(SklearnForecaster):
    """
    DecisionTree — A non-linear tree-based regressor for pointwise time series forecasting.

    Overview:
        This forecaster applies a standard Decision Tree Regressor to supervised
        time series forecasting by learning recursive partition structures over the
        feature space. Decision trees naturally capture nonlinear relationships and
        interaction effects without requiring feature scaling or strong parametric
        assumptions. When combined with the direct forecasting strategy (one model
        per horizon), they provide a fast and interpretable baseline for classical
        forecasting tasks.

    Parameters
    ----------
    model_config : dict, optional
        Model hyperparameters. If None, sklearn defaults are used.
        Supported keys include:
        - model : str
        - max_depth : int
        - min_samples_split : int
        - min_samples_leaf : int
        - criterion : str  

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to invert normalization during output reconstruction.
    sampling : str, default="none"
        Window sampling strategy used during training.
    sampling_rate : float, default=1.0
        Fraction of windows to sample.
    use_direct_forecast : bool, default=True
        Whether to train one model per forecast horizon.
    verbose : bool, default=True
        Whether to print training progress information.
    random_state : int, default=42
        Random seed for reproducibility.

    seq_len : int, optional
        Length of the historical input window.
    label_len : int, optional
        Conditioning length for decoder-style models (unused here).
    pred_len : int, optional
        Forecasting horizon.
    num_features : int, optional
        Number of input channels.
    device : str, optional
        Kept for API compatibility; not used for sklearn models.

    References
    ----------
    .. [1] Scikit-learn DecisionTreeRegressor documentation:  
           https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html
    """

    _tags = {"capability:probabilistic": True, "capability:multivariate": False}  # __init__ rejects num_features > 1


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
        
        self.model_type = "DecisionTree"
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
    