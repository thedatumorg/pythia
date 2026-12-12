import importlib
import pandas as pd
import numpy as np
import time
from sklearn.tree import DecisionTreeRegressor
import sklearn
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, SGDRegressor, BayesianRidge, OrthogonalMatchingPursuit, ARDRegression, Lars
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import BaseEstimator, RegressorMixin

from ...data.data_utils import split_time
from ...data.dataset import TimeSeriesDataset

from ...utils.frame import long_to_wide, wide_to_long, detect_format

from ..base import BaseForecaster
import logging

logger = logging.getLogger(__name__)

_SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def _passive_aggressive(C, max_iter, tol, random_state):
    """Passive-aggressive (PA-I) regressor for the installed scikit-learn.

    scikit-learn 1.8 deprecated ``PassiveAggressiveRegressor`` (removed in 1.10) in favour of
    ``SGDRegressor(learning_rate="pa1")``, which gives the same predictions.
    """
    if _SKLEARN_VERSION >= (1, 8):
        return SGDRegressor(loss="epsilon_insensitive", penalty=None, learning_rate="pa1", eta0=C,
                            max_iter=max_iter, tol=tol, random_state=random_state)
    from sklearn.linear_model import PassiveAggressiveRegressor
    return PassiveAggressiveRegressor(C=C, max_iter=max_iter, tol=tol, random_state=random_state)


# look-back window used when a forecaster is created without seq_len (same default as the DL models)
DEFAULT_SEQ_LEN = 96

# quantile forecasts (quantiles=[...]) by model type:
#   gaussian - Bayesian linear models: predictive mean and std (predict(return_std=True))
#   loss     - one extra model per quantile level trained with the quantile (pinball) loss
#   multi    - one extra model with a multi-quantile objective (XGBoost reg:quantileerror)
#   forest   - quantile regression forest: training targets weighted by the leaves a sample falls in
#   knn      - quantiles of the nearest neighbours' targets
QUANTILE_METHODS = {
    "BayesianRidge": "gaussian", "ARDRegression": "gaussian",
    "GradientBoosting": "loss", "LightGBM": "loss",
    "XGBoost": "multi",
    "RandomForest": "forest", "ExtraTrees": "forest", "DecisionTree": "forest",
    "KNeighbors": "knn",
}


def _split_pipeline(est):
    """(preprocessing steps or None, final estimator) of a Pipeline or a bare estimator."""
    if isinstance(est, Pipeline):
        return est[:-1], est[-1]
    return None, est


def _forest_quantiles(trees, Xt_train, y_train, Xt, quantiles):
    """Quantile regression forest (Meinshausen, 2006): each tree gives the training samples sharing a
    test sample's leaf weight 1 / leaf size; the weights are averaged over the trees and the
    weighted quantiles of the training targets are returned. y_train (N, H) -> (len(Xt), H, Q)."""
    from scipy import sparse
    N, M = len(y_train), len(Xt)
    W = sparse.csr_matrix((M, N))
    for tree in trees:
        leaf_train, leaf_test = tree.apply(Xt_train), tree.apply(Xt)
        leaves, inv, counts = np.unique(leaf_train, return_inverse=True, return_counts=True)
        A = sparse.csr_matrix((1.0 / counts[inv], (inv, np.arange(N))), shape=(len(leaves), N))
        W = W + A[np.searchsorted(leaves, leaf_test)]
    W = (W / len(trees)).tocsc()
    y_train = np.asarray(y_train, dtype=float).reshape(N, -1)
    out = np.empty((M, y_train.shape[1], len(quantiles)))
    for h in range(y_train.shape[1]):
        order = np.argsort(y_train[:, h], kind="stable")
        Wh = W[:, order].tocsr()                         # columns in target order
        Wh.sort_indices()
        cum = np.cumsum(Wh.data)
        start = np.concatenate([[0.0], cum])[Wh.indptr[:-1]]
        total = cum[Wh.indptr[1:] - 1] - start
        y_sorted = y_train[order, h]
        for k, q in enumerate(quantiles):
            pos = np.searchsorted(cum, start + q * total - 1e-12, side="left")
            pos = np.clip(pos, Wh.indptr[:-1], Wh.indptr[1:] - 1)
            out[:, h, k] = y_sorted[Wh.indices[pos]]
    return out


class LastValueMultiHorizonRegressor(BaseEstimator, RegressorMixin):
    """Repeat the latest observed value across the forecast horizon."""

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]
        self.y_was_1d_ = y.ndim == 1
        self.n_outputs_ = 1 if self.y_was_1d_ else y.shape[1]

        return self

    def predict(self, X):
        X = np.asarray(X)

        # X[:, -1] is the latest observed value for this channel
        last_value = X[:, -1]

        if self.y_was_1d_:
            return last_value

        return np.repeat(
            last_value[:, None],
            repeats=self.n_outputs_,
            axis=1,
        )


class SklearnForecaster(BaseForecaster):
    """
    A unified forecaster for scikit-learn regression models for time series forecasting.
    
    This class provides a structured approach to:
    1. Initialize a specific sklearn model type
    2. Train it on historical data
    3. Generate forecasts on test data using rolling forecasting
       with model updates when new data becomes available
    
    Supported models:
    - DecisionTree
    - LinearRegression
    - Ridge
    - Lasso
    - ElasticNet
    - KNeighbors
    - SVR
    - RandomForest
    - GradientBoosting
    - Huber
    - ExtraTrees
    - AdaBoost
    - XGBoost
    """

    _tags = {"family": "machine_learning"}  # scikit-learn is a core dependency

    def __init__(self, 
                 model_type='RandomForest',
                 model_config=None,
                 dataset_config=None,
                 inverse=False,
                 num_features=None,
                 sampling="none",
                 sampling_rate=1.0,
                 use_direct_forecast=True,
                 verbose=True,
                 random_state=42):
        
        self.model_type = model_type
        self.seq_len = dataset_config.get('sequence_length', 16)
        self.pred_len = dataset_config.get('horizon', 16)
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config
        self.use_direct_forecast = use_direct_forecast

        self.num_features = num_features
        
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
            "pa_C": 1.0,
            "pa_max_iter": 500,
            "pa_tol": 1e-3,
            "bayesianridge_max_iter": 300,
            "bayesianridge_tol": 1e-3,
            "omp_n_nonzero_coefs": None,
            "ard_max_iter": 300,
            "ard_tol": 1e-3,
            "lars_n_nonzero_coefs": 500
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

    def _resolve_max_train_samples(self, n_features):
        """Resolve per-channel max train samples for channel-wise sklearn."""
        if self.max_train_samples is not None:
            return int(self.max_train_samples)

        n_features = max(1, int(n_features))
        return max(1, int(self.max_total_train_samples // n_features))


    def _cap_indices_evenly(self, idx, max_samples):
        """Evenly downsample idx to at most max_samples."""
        idx = np.asarray(idx, dtype=int)

        if len(idx) <= max_samples:
            return idx

        pos = np.linspace(0, len(idx) - 1, int(max_samples), dtype=int)
        return idx[pos]
    
    def _initialize_model(self):

        self.max_train_samples = self.model_config.get("max_train_samples", None)
        self.max_total_train_samples = self.model_config.get("max_total_train_samples", 100_000)

        """Initialize the selected sklearn model"""
        # constructors, so only the requested estimator is built (and its package imported)
        base_estimators = {
            "DecisionTree": lambda: DecisionTreeRegressor(
                max_depth=self.model_config.get("max_depth", None),
                random_state=self.random_state),
            "LinearRegression": lambda: LinearRegression(),
            "LightGBM": lambda: importlib.import_module("lightgbm").LGBMRegressor(
                n_estimators=self.model_config.get("n_estimators", 100),
                learning_rate=self.model_config.get("learning_rate", 0.1),
                max_depth=self.model_config.get("max_depth", 5),
                num_leaves=self.model_config.get("num_leaves", 31),
                random_state=self.random_state,
                # silence LightGBM's per-fit [Info] console output (does not affect training)
                verbose=self.model_config.get("verbose", -1),
            ),
            "BayesianRidge": lambda: BayesianRidge(
                max_iter=self.model_config.get("bayesianridge_max_iter", 300),
                tol=self.model_config.get("bayesianridge_tol", 1e-3)
            ),
            "SGDRegressor": lambda: SGDRegressor(
                loss=self.model_config.get("sgd_loss", "squared_error"),
                penalty=self.model_config.get("sgd_penalty", "l2"),
                alpha=self.model_config.get("sgd_alpha", 1e-4),
                max_iter=self.model_config.get("sgd_max_iter", 500),
                tol=self.model_config.get("sgd_tol", 1e-3),
                random_state=self.random_state,
            ),
            "PassiveAggressive": lambda: _passive_aggressive(
                C=self.model_config.get("pa_C", 1.0),
                max_iter=self.model_config.get("pa_max_iter", 500),
                tol=self.model_config.get("pa_tol", 1e-3),
                random_state=self.random_state,
            ),
            "OrthogonalMatchingPursuit": lambda: OrthogonalMatchingPursuit(
                n_nonzero_coefs=self.model_config.get("omp_n_nonzero_coefs", None),
            ),
            "ARDRegression": lambda: ARDRegression(
                max_iter=self.model_config.get("ard_max_iter", 300),
                tol=self.model_config.get("ard_tol", 1e-3)
            ),
            "Lars": lambda: Lars(
                n_nonzero_coefs=self.model_config.get("lars_n_nonzero_coefs", 500)
            ),
            "Ridge": lambda: Ridge(alpha=self.model_config.get("ridge_alpha", 1.0)),
            "Lasso": lambda: Lasso(alpha=self.model_config.get("lasso_alpha", 1.0)),
            "ElasticNet": lambda: ElasticNet(
                alpha=self.model_config.get("elastic_alpha", 1.0), 
                l1_ratio=self.model_config.get("elastic_l1", 0.5),
                random_state=self.random_state
            ),
            "KNeighbors": lambda: KNeighborsRegressor(
                n_neighbors=self.model_config.get("n_neighbors", 5)
            ),
            "SVR": lambda: SVR(
                kernel='rbf', 
                C=self.model_config.get("C", 1.0), 
                epsilon=self.model_config.get("epsilon", 0.1)
            ),
            "RandomForest": lambda: RandomForestRegressor(
                n_estimators=self.model_config.get("random_forest_n_estimators", 100), 
                max_depth=self.model_config.get("random_forest_max_depth"),
                random_state=self.random_state
            ),
            "GradientBoosting": lambda: GradientBoostingRegressor(
                n_estimators=self.model_config.get("gradient_boost_n_estimators", 100), 
                learning_rate=self.model_config.get("learning_rate", 0.1),
                max_depth=1,
                random_state=self.random_state
            ),
            "Huber": lambda: HuberRegressor(max_iter=self.model_config.get("max_iter", 1000), 
                                    epsilon=1.35, 
                                    tol=self.model_config.get("tol", 1e-3),         
                                    warm_start=False,   
                                    alpha=self.model_config.get("alpha", 0.1)
                                    ),
            "ExtraTrees": lambda: ExtraTreesRegressor(
                n_estimators=self.model_config.get("extra_trees_n_estimators", 100),
                max_depth=self.model_config.get("max_depth", None),
                random_state=self.random_state,
                n_jobs=self.model_config.get(
                    "n_jobs", 4
                ),
            ),
            "AdaBoost": lambda: AdaBoostRegressor(
                n_estimators=self.model_config.get("adaboost_n_estimators", 50),
                learning_rate=self.model_config.get("adaboost_learning_rate", 1.0),
                random_state=self.random_state
            ),
            "XGBoost": lambda: importlib.import_module("xgboost").XGBRegressor(
                n_estimators=self.model_config.get("xgb_n_estimators", 100),
                max_depth=self.model_config.get("xgb_max_depth", 6),
                learning_rate=self.model_config.get("xgb_learning_rate", 0.1),
                subsample=self.model_config.get("xgb_subsample", 0.8),
                colsample_bytree=self.model_config.get("xgb_colsample_bytree", 0.8),
                objective=self.model_config.get("xgb_objective", 'reg:squarederror'),
                random_state=self.random_state
            )
        }
        
        if self.model_type not in base_estimators:
            raise ValueError(
                f"Unknown model type: {self.model_type}. Choose from {list(base_estimators.keys())}"
            )

        base_model = base_estimators[self.model_type]()
        base_model = self._wrap_with_preprocessing(base_model)

        self.batch_size = 1

        if self.use_direct_forecast:
            return MultiOutputRegressor(
                base_model,
                n_jobs=self.model_config.get(
                    "multioutput_n_jobs", 1
                ),
            )
        else:
            return base_model

        
    
    def _wrap_with_preprocessing(self, model):
        """Optionally wrap model with preprocessing pipeline."""
        use_preprocessing = self.model_config.setdefault("use_preprocessing", True)
        if not use_preprocessing:
            logger.debug("Preprocessing is disabled. Using raw features for modeling.")
            return model

        steps = []

        if self.model_config.setdefault("use_variance_threshold", True):
            steps.append(("var", VarianceThreshold(
                threshold=self.model_config.get("variance_threshold", 1e-12)
            )))
            logger.debug('%s %s', "[Model Init] Added VarianceThreshold preprocessing step with threshold:", self.model_config.get("variance_threshold", 1e-12))

        if self.model_config.setdefault("use_scaler", True):
            steps.append(("scaler", StandardScaler()))
            logger.debug("[Model Init] Added StandardScaler preprocessing step.")

        steps.append(("model", model))
        return Pipeline(steps)

    def _prepare_features(self, X, is_training=False):
        """
        Prepare features for sklearn models.
        For time series, we need to flatten the input sequences.
        """
        # Reshape X from [batch_size, seq_len] or [batch_size, seq_len, features]
        # to [batch_size, seq_len*features]

        if len(X.shape) == 3:
            # Multivariate case
            batch_size, seq_len, n_features = X.shape
            X_reshaped = X.reshape(batch_size, seq_len * n_features)
        else:
            # Univariate case
            batch_size, seq_len = X.shape
            n_features = 1
            X_reshaped = X.reshape(batch_size, seq_len)
        
        # Scale features
        if self.norm:
            if is_training:
                X_scaled = self.scaler.fit_transform(X_reshaped)
                
                # Create feature names for potential feature importance analysis
                self.feature_names = []
                for t in range(seq_len):
                    for f in range(n_features):
                        self.feature_names.append(f"t-{seq_len-t}_feature-{f}")
            else:
                X_scaled = self.scaler.transform(X_reshaped)
        else:
            X_scaled = X_reshaped.copy()
        
        return X_scaled
    
    def _prepare_features_channelwise(self, X, is_training=False):
        X = np.asarray(X)

        if X.ndim == 2:
            X = X[:, :, None]

        if X.ndim != 3:
            raise ValueError(f"Expected X with shape (N, L) or (N, L, C), got {X.shape}")

        N, L, C = X.shape
        effective_lags = min(self.model_config.get("sklearn_lags", L), L)

        X = X[:, -effective_lags:, :]

        X_list = []
        for c in range(C):
            X_c = X[:, :, c]  # (N, effective_lags)
            X_list.append(X_c)

        self.n_channels = C
        self.effective_lags = effective_lags

        return X_list
    
    def _prepare_targets(self, y):
        """
        Prepare target values for sklearn models.
        For direct forecasting, we need to reshape the targets.
        """
        if len(y.shape) == 3:
            # Target has shape [batch_size, pred_len, features]
            batch_size, pred_len, n_features = y.shape
            if self.use_direct_forecast:
                # For direct forecasting, reshape to [batch_size, pred_len*features]
                y_reshaped = y.reshape(batch_size, pred_len * n_features)
            else:
                # For recursive forecasting, we only need the first step
                y_reshaped = y[:, 0, :].reshape(batch_size, n_features)
        else:
            # Target has shape [batch_size, pred_len]
            batch_size, pred_len = y.shape
            if self.use_direct_forecast:
                # For direct forecasting, keep as is
                y_reshaped = y
            else:
                # For recursive forecasting, we only need the first step
                y_reshaped = y[:, 0].reshape(-1, 1)
                
        return y_reshaped

    def _prepare_targets_channelwise(self, y):
        y = np.asarray(y)

        if y.ndim == 2:
            y = y[:, :, None]

        if y.ndim != 3:
            raise ValueError(f"Expected y with shape (N, H) or (N, H, C), got {y.shape}")

        N, H, C = y.shape

        y_list = []
        for c in range(C):
            y_c = y[:, :, c]  # (N, pred_len)
            y_list.append(y_c)

        return y_list
    

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):


        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")


        X_list_train, y_list_train,  fcts_list_train = [], [], []
        X_list_val, y_list_val, fcts_list_val = [], [], []

        avg_ts_len = 0
        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            avg_ts_len += df_sid['date'].nunique() 

            train_df, val_df = split_time(df_sid, 
                                          ratio=val_ratio, 
                                          seq_len=self.seq_len)
            
            if len(train_df) < self.seq_len + self.pred_len:
                raise ValueError("Not enough data for training.")
            if len(val_df) < self.seq_len + self.pred_len: 
                raise ValueError("Not enough data for validation.")
            
            train_set = TimeSeriesDataset(data_df=train_df,
                                          seq_length=self.seq_len,
                                          pred_length=self.pred_len,
                                          norm=self.norm
                                          )
        
            X_train, y_train, fcts_train, scaler = train_set.get_data()

            self.scaler = scaler # BUG: fix in the future (scaler should be different across sid)

            # Prepare features and targets for sklearn models
            X_train_prepared = self._prepare_features_channelwise(X_train, is_training=True)
            y_train_prepared = self._prepare_targets_channelwise(y_train)

            # rolling strategy + max sample cap
            N = X_train_prepared[0].shape[0]

            if getattr(self, "rolling_strategy_train", None) is not None:
                idx = self.rolling_strategy_train.choose_indices(N)
            else:
                idx = np.arange(N, dtype=int)

            max_train_samples = self._resolve_max_train_samples(
                n_features=len(X_train_prepared)
            )

            idx = self._cap_indices_evenly(idx, max_train_samples)

            X_train_prepared = [X_c[idx] for X_c in X_train_prepared]
            y_train_prepared = [y_c[idx] for y_c in y_train_prepared]
            fcts_train = fcts_train[idx]

            X_list_train.append(X_train_prepared)
            y_list_train.append(y_train_prepared)
            fcts_list_train.append(fcts_train)

            val_set = TimeSeriesDataset(data_df=val_df,
                                        seq_length=self.seq_len,
                                        pred_length=self.pred_len,
                                        norm=self.norm
                                        )


        
            X_val, y_val, fcts_val,  _ = val_set.get_data()

            # Prepare features and targets for sklearn models
            X_val_prepared = self._prepare_features_channelwise(X_val, is_training=False)
            y_val_prepared = self._prepare_targets_channelwise(y_val)

            # rolling strategy
            if getattr(self, "rolling_strategy_train", None) is not None:
                N = X_val_prepared[0].shape[0]
                idx = self.rolling_strategy_train.choose_indices(N)

                X_val_prepared = [X_c[idx] for X_c in X_val_prepared]
                y_val_prepared = [y_c[idx] for y_c in y_val_prepared]
                fcts_val = fcts_val[idx]

            X_list_val.append(X_val_prepared)
            y_list_val.append(y_val_prepared)
            fcts_list_val.append(fcts_val)

        # concatenate across sid
        n_channels = len(X_list_train[0])
        self.X_train_list = [
            np.concatenate([X_sid[c] for X_sid in X_list_train], axis=0)
            for c in range(n_channels)
        ]
        self.y_train_list = [
            np.concatenate([y_sid[c] for y_sid in y_list_train], axis=0)
            for c in range(n_channels)
        ]

        self.X_val_list = [
            np.concatenate([X_sid[c] for X_sid in X_list_val], axis=0)
            for c in range(n_channels)
        ]
        self.y_val_list = [
            np.concatenate([y_sid[c] for y_sid in y_list_val], axis=0)
            for c in range(n_channels)
        ]

        self.n_channels = n_channels

        self.fcts_train = np.concatenate(fcts_list_train, axis=0)
        self.fcts_val = np.concatenate(fcts_list_val, axis=0)
        
        
        if self.verbose:
            logger.debug(f"Prepared -{sid}- training data shape: {self.X_train_list[0].shape}, {self.y_train_list[0].shape} | n_channels: {len(self.X_train_list)}")
            logger.debug(f"Prepared -{sid}- val data shape: {self.X_val_list[0].shape}, {self.y_val_list[0].shape} | n_channels: {len(self.X_val_list)}")

        # update model param to avoid potential memory/running time issue when training data is extremely long
        avg_ts_len = avg_ts_len / len(ids)
        
        if avg_ts_len >= 50000:
            self._adjust_treemodel_if_needed(avg_ts_len)

        return 

    def _adjust_knn_neighbors_if_needed(self):
        """Adjust KNN n_neighbors based on current training set size."""
        if self.model_type.lower() != "kneighbors":
            return

        # training windows are stored per channel; the smallest channel bounds k
        n_samples = min(len(X_c) for X_c in self.X_train_list)
        if n_samples <= 0:
            raise ValueError("Training data is empty.")

        target_k = self.model_config.get("n_neighbors", 5)
        actual_k = min(target_k, n_samples)

        if actual_k < target_k:
            logger.info(f"Adjusting KNeighbors n_neighbors from {target_k} to {actual_k} due to limited training samples.", extra={"tag": "model-config"})
            # per-channel estimators are created later by _initialize_model() from model_config
            self.model_config["n_neighbors"] = actual_k

    def _adjust_treemodel_if_needed(self, ts_len):
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.pipeline import Pipeline

        # 1. Only apply to tree ensembles
        model_name = getattr(self, "model_type", "").lower()
        if model_name not in ["randomforest", "extratrees"]:
            return

        # 2. Safely peel the wrapper onion: MultiOutputRegressor -> Pipeline -> Actual Tree
        is_multioutput = isinstance(self.model, MultiOutputRegressor)
        base_estimator = self.model.estimator if is_multioutput else self.model

        is_pipeline = isinstance(base_estimator, Pipeline)
        if is_pipeline:
            # The actual forecasting model is typically the last step in the pipeline
            step_name, actual_tree_model = base_estimator.steps[-1]
        else:
            actual_tree_model = base_estimator

        # Thresholds for scaling down
        length_threshold1 = 50000 
        length_threshold2 = 100000
        
        # Safely get current params from the actual tree
        current_n_estimators = getattr(actual_tree_model, "n_estimators", 100)
        current_max_depth = getattr(actual_tree_model, "max_depth", None)
            
        # 3. Check the LARGEST threshold first
        if ts_len >= length_threshold2:
            new_n_estimators = min(current_n_estimators, 30)
            new_max_depth = 10 if current_max_depth is None else min(current_max_depth, 10)
            
            logger.warning(f"⚠️ [Warning] {self.model_type} detected MASSIVE data ({ts_len} samples).")
            logger.debug(f"📉 Level 2 Downgrade: n_estimators ({current_n_estimators} -> {new_n_estimators}), max_depth -> {new_max_depth}")
            
        elif ts_len >= length_threshold1:
            new_n_estimators = min(current_n_estimators, 50)
            new_max_depth = 10 if current_max_depth is None else min(current_max_depth, 10)
            
            logger.warning(f"⚠️ [Warning] {self.model_type} detected LARGE data ({ts_len} samples).")
            logger.debug(f"📉 Level 1 Downgrade: n_estimators ({current_n_estimators} -> {new_n_estimators}), max_depth -> {new_max_depth}")
            
        else:
            # No downgrade needed, just ensure full multicore utilization
            new_n_estimators = current_n_estimators
            new_max_depth = current_max_depth

        # 4. Apply parameters using the correct Sklearn protocol
        if is_pipeline:
            # For pipelines, parameters must be prefixed with the step name (e.g., 'model__n_estimators')
            base_estimator.set_params(**{
                f"{step_name}__n_estimators": new_n_estimators,
                f"{step_name}__max_depth": new_max_depth,
                f"{step_name}__n_jobs": -1
            })
        else:
            base_estimator.set_params(
                n_estimators=new_n_estimators,
                max_depth=new_max_depth,
                n_jobs=-1 
            )

        # 5. Re-assign back to wrapper if necessary
        if is_multioutput:
            self.model.estimator = base_estimator
            
        return


    def _adjust_training_data_size_for_efficiency(self):
        """Adjust training data size for model training efficiency"""
        max_training_size = self.model_config.get("max_training_size", None)

        if max_training_size is not None:

            for c in range(self.n_channels):
                ts_num = self.X_train_list[c].shape[0]
                if ts_num > max_training_size:
                    downsample_factor = ts_num // max_training_size
                    self.X_train_list[c] = self.X_train_list[c][::downsample_factor][-max_training_size:]
                    self.y_train_list[c] = self.y_train_list[c][::downsample_factor][-max_training_size:]

            logger.info(f"Adjust training data size for efficiency completed. From {ts_num} samples to {self.X_train_list[c].shape[0]} samples.", extra={"tag": "model-config"})

        return

       



    def fit(self, data_df, val_ratio=0.25, norm=False, rolling_strategy=None):
        """Fit the model given the training data (pd.DataFrame)"""
        try:
            # seq_len=None (the constructor default) means the default look-back window, as for
            # the deep-learning models; split_time(seq_len=None) is the statistical-model split
            if self.seq_len is None:
                self.seq_len = DEFAULT_SEQ_LEN
                logger.info(f"seq_len not given; using the default look-back window of {DEFAULT_SEQ_LEN} steps.",
                            extra={"tag": "model-config"})

            self.norm = norm

            if rolling_strategy is not None:
                self.rolling_strategy_train = rolling_strategy
            
            self._prepare_train_val_data(data_df, val_ratio)

            # address knn K setting issue when training data is limited
            self._adjust_knn_neighbors_if_needed()


            # [Model Efficiency] Adjust training data size for model training efficiency
            self._adjust_training_data_size_for_efficiency()
            
            # Fit the model
            start_time = time.time()

            self.models = []

            variance_threshold = self.model_config.get(
                "variance_threshold",
                1e-12,
            )

            for c in range(self.n_channels):
                X_c = np.asarray(self.X_train_list[c])
                y_c = np.asarray(self.y_train_list[c])

                # Match VarianceThreshold's feature-wise check before building
                # the regular estimator. A constant channel has no usable lag
                # feature, so forecast it by repeating its latest value.
                feature_variances = np.nanvar(X_c, axis=0)
                has_variable_feature = np.any(
                    np.isfinite(feature_variances)
                    & (feature_variances > variance_threshold)
                )

                if not has_variable_feature:
                    logger.debug(f"[Constant Channel] channel={c}: "
                        "all lag features have zero/negligible variance. "
                        "Using last-value forecast.")
                    model_c = LastValueMultiHorizonRegressor()
                    model_c.fit(X_c, y_c)
                    self.models.append(model_c)
                    continue

                model_c = self._initialize_model()

                try:
                    model_c.fit(X_c, y_c)
                except Exception as e:
                    error_msg = str(e)
                    is_huber_convergence_error = (
                        self.model_type.lower() == "huber"
                        and (
                            "ABNORMAL_TERMINATION_IN_LNSRCH" in error_msg
                            or "convergence failed" in error_msg.lower()
                        )
                    )

                    if not is_huber_convergence_error:
                        raise

                    logger.warning(f"⚠️ [Huber Warning] Numerical instability "
                        f"detected for channel={c}. Retrying this channel "
                        "with jitter...")

                    # Retry only the failed channel. Use a deterministic RNG so
                    # the fallback remains reproducible for a fixed seed.
                    rng = np.random.default_rng(self.random_state + c)
                    X_jitter = X_c + rng.normal(0, 1e-7, X_c.shape)
                    y_jitter = y_c + rng.normal(0, 1e-7, y_c.shape)

                    model_c = self._initialize_model()
                    try:
                        model_c.fit(X_jitter, y_jitter)
                    except Exception:
                        logger.error(f"🚨 Critical: Huber failed for channel={c} "
                            "even after jittering.")
                        raise

                    logger.debug(f"✅ Jittering resolved the Huber convergence issue "
                        f"for channel={c}.")

                self.models.append(model_c)



            if self.quantiles:
                self._fit_quantile_models()

            training_time = time.time() - start_time
            
            if self.verbose:
                logger.debug(f"Training completed in {training_time:.2f} seconds")
            
            val_preds = [self.models[c].predict(self.X_val_list[c]) for c in range(self.n_channels)]
            training_time = time.time() - start_time
            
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

    def _prepare_test_data(self, data_df: pd.DataFrame):
        """
        Prepare test data for multi-series long-format input (no rolling):
        expects columns [id, date, cols, data] (id optional; if missing, treated as single-series).

        Builds sliding windows per id, concatenates across ids,
        and returns a DataLoader. Also stores per-window metadata:
        - self.fcts_test        : np.ndarray shape (N_total,)
        - self.window_ids_test  : list[str] or np.ndarray of ids per window (len N_total)
        """
        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")

        X_list, y_list, fcts_list, win_ids = [], [], [], []
        future_dfs = []
        
        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # get the future date df (dummy)
            future_dates = self._prepare_future_date(df_sid, self.pred_len)

            # TimeSeriesDataset pivots channels into sorted columns, so predictions come out
            # in sorted channel order; the future frame must use the same order.
            col_order = sorted(df_sid["cols"].drop_duplicates().tolist())

            future_df_sid = pd.DataFrame({
                "id":   df_sid["id"].iloc[0],
                "date": np.repeat(future_dates, len(col_order)),
                "cols": np.tile(col_order, len(future_dates)),
                "data": np.nan,
            })
            future_dfs.append(future_df_sid)

            # append and sort (id, date, cols)
            df_sid_ext = (
                pd.concat([df_sid, future_df_sid], ignore_index=True)
                .sort_values(["id", "date", "cols"], kind="stable")
                .reset_index(drop=True)
            )

            # generate sequence (sliding window w/ stride=1)
            test_set = TimeSeriesDataset(
                data_df=df_sid_ext,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                scaler=self.scaler,                  
                sampling="none",                 
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
            )
            X_i, y_i, fcts_i, _ = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self.feat_col_name = test_set.get_feature_col_name()

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            if len(X_i[-1]) < self.seq_len:
                raise ValueError(f"Test data sequences are not long enough ({len(X_i[-1])}) compared with seq_len={self.seq_len}.")
            
            # Prepare channel-wise features/targets, as in _prepare_test_data_rolling(),
            # because fit() trains one estimator per channel (self.models[c]).
            X_i_prepared = self._prepare_features_channelwise(X_i, is_training=False)
            y_i_prepared = self._prepare_targets_channelwise(y_i)

            # non-rolling: keep only the last window (the one ending at the forecast origin)
            X_list.append([X_c[-1:] for X_c in X_i_prepared])
            y_list.append([y_c[-1:] for y_c in y_i_prepared])
            fcts_list.append(fcts_i[-1:])
            win_ids.append(sid)

        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids, per channel
        n_channels = len(X_list[0])
        self.X_test_list = [
            np.concatenate([X_sid[c] for X_sid in X_list], axis=0)
            for c in range(n_channels)
        ]
        self.y_test_list = [
            np.concatenate([y_sid[c] for y_sid in y_list], axis=0)
            for c in range(n_channels)
        ]
        self.fcts_test = np.concatenate(fcts_list, axis=0)
        self.window_ids_test = np.array(win_ids)

        # concatenate all future dfs
        self.future_df_all = pd.concat(future_dfs, ignore_index=True)

        if self.verbose:
            logger.debug(f"Test data shape: X_test: {self.X_test_list[0].shape}, y_test: {self.y_test_list[0].shape} | n_channels: {len(self.X_test_list)}")

        return None

    def _prepare_test_data_rolling(self, data_df: pd.DataFrame):
        """
        Prepare test data for multi-series long-format input:
        expects columns [id, date, cols, data] (id optional; if missing, treated as single-series).

        Builds sliding windows per id, concatenates across ids, applies optional rolling sampler,
        and returns a DataLoader. Also stores per-window metadata:
        - self.fcts_test        : np.ndarray shape (N_total,)
        - self.window_ids_test  : list[str] or np.ndarray of ids per window (len N_total)
        """

        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")


        X_list, y_list, fcts_list, win_ids = [], [], [], []

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # generate sequence (sliding window w/ stride=1)
            test_set = TimeSeriesDataset(
                data_df=df_sid,
                seq_length=self.seq_len,
                pred_length=self.pred_len,
                scaler=self.scaler,                  # if you normalized beforehand, pass per-id scaler as needed
                sampling="none",                     # sampling is handled by rolling_strategy below
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
            )
            X_i, y_i, fcts_i, _ = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self.feat_col_name = test_set.get_feature_col_name()

            # Prepare features and targets for sklearn models
            X_i_prepared = self._prepare_features_channelwise(X_i, is_training=False)
            y_i_prepared = self._prepare_targets_channelwise(y_i)

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy", None) is not None:
                N = X_i_prepared[0].shape[0]
                idx = self.rolling_strategy.choose_indices(N)

                X_i_prepared = [X_c[idx] for X_c in X_i_prepared]
                y_i_prepared = [y_c[idx] for y_c in y_i_prepared]
                fcts_i = fcts_i[idx]

            X_list.append(X_i_prepared)
            y_list.append(y_i_prepared)
            fcts_list.append(fcts_i)
            n_windows = X_i_prepared[0].shape[0]
            win_ids.extend([sid] * n_windows)

            assert len(fcts_i) == n_windows, f"Length of fcts_i ({len(fcts_i)}) does not match number of windows ({n_windows}) for id={sid}."

        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        n_channels = len(X_list[0])

        self.X_test_list = [
            np.concatenate([X_sid[c] for X_sid in X_list], axis=0)
            for c in range(n_channels)
        ]
        self.y_test_list = [
            np.concatenate([y_sid[c] for y_sid in y_list], axis=0)
            for c in range(n_channels)
        ]
        self.fcts_test = np.concatenate(fcts_list, axis=0)
        self.window_ids_test = np.array(win_ids)

        if self.verbose:
            logger.debug(f"Test data shape: X_test: {self.X_test_list[0].shape}, y_test: {self.y_test_list[0].shape} | n_channels: {len(self.X_test_list)}")

        return None


    # -------------------------
    # quantile forecasts (capability:probabilistic)
    # -------------------------
    def _quantile_method(self):
        method = QUANTILE_METHODS.get(self.model_type)
        if method is None:
            raise ValueError(f"{self.model_type} has no quantile forecasts")
        # without direct forecasting, forests and KNN are one native multi-output model over the horizon
        if not self.use_direct_forecast and method not in ("forest", "knn"):
            raise ValueError("quantile forecasts need direct forecasting (use_direct_forecast=True)")
        return method

    def _fit_quantile_models(self):
        """Fit what the quantile forecasts need, per channel (the point models stay as they are)."""
        method = self._quantile_method()
        self.q_models, self.q_train = [], []
        for c in range(self.n_channels):
            X_c, y_c = np.asarray(self.X_train_list[c]), np.asarray(self.y_train_list[c])
            if isinstance(self.models[c], LastValueMultiHorizonRegressor):   # constant channel
                self.q_models.append(None); self.q_train.append(None)
                continue
            fitted = None
            if method == "loss":     # one model per level, same hyperparameters, quantile loss
                fitted = []
                for q in self.quantiles:
                    m = self._initialize_model()
                    _, inner = _split_pipeline(m.estimator)
                    if self.model_type == "GradientBoosting":
                        inner.set_params(loss="quantile", alpha=q)
                    else:   # LightGBM
                        inner.set_params(objective="quantile", alpha=q)
                    fitted.append(m.fit(X_c, y_c))
            elif method == "multi":  # XGBoost: all levels in one model per horizon step
                m = self._initialize_model()
                _, inner = _split_pipeline(m.estimator)
                inner.set_params(objective="reg:quantileerror", quantile_alpha=np.asarray(self.quantiles))
                fitted = m.fit(X_c, y_c)
            self.q_models.append(fitted)
            self.q_train.append((X_c, y_c) if method in ("forest", "knn") else None)

    def _predict_quantiles_channel(self, c, X_c, point_c):
        """Quantile forecasts of channel c: shape (N, pred_len, Q)."""
        method = self._quantile_method()
        Q, H = len(self.quantiles), self.pred_len
        X_c = np.asarray(X_c)
        if isinstance(self.models[c], LastValueMultiHorizonRegressor):
            return np.repeat(np.asarray(point_c)[..., None], Q, axis=-1)
        if method == "loss":
            out = np.stack([np.asarray(m.predict(X_c)).reshape(len(X_c), H) for m in self.q_models[c]], axis=-1)
        elif method == "multi":
            out = np.stack([np.asarray(est.predict(X_c)).reshape(len(X_c), Q)
                            for est in self.q_models[c].estimators_], axis=1)
        elif method in ("forest", "knn"):
            X_tr, y_tr = self.q_train[c]
            # direct: one model per horizon step; otherwise one multi-output model for all steps
            models = (list(enumerate(self.models[c].estimators_)) if self.use_direct_forecast
                      else [(slice(None), self.models[c])])
            per = []
            for h, est in models:
                pre, inner = _split_pipeline(est)
                Xt = pre.transform(X_c) if pre is not None else X_c
                Xt_tr = pre.transform(X_tr) if pre is not None else X_tr
                y_h = y_tr[:, h].reshape(len(y_tr), -1)
                if method == "forest":
                    trees = getattr(inner, "estimators_", [inner])   # DecisionTree: itself
                    per.append(_forest_quantiles(trees, Xt_tr, y_h, Xt, self.quantiles))
                else:
                    idx = inner.kneighbors(Xt, return_distance=False)
                    per.append(np.moveaxis(np.quantile(y_h[idx], self.quantiles, axis=1), 0, -1))
            out = np.concatenate(per, axis=1)
        else:
            per_h = []
            for h, est in enumerate(self.models[c].estimators_):
                pre, inner = _split_pipeline(est)
                Xt = pre.transform(X_c) if pre is not None else X_c
                from scipy.stats import norm   # gaussian: Bayesian linear models
                mean, std = inner.predict(Xt, return_std=True)
                per_h.append(mean[:, None] + std[:, None] * norm.ppf(self.quantiles)[None, :])
            out = np.stack(per_h, axis=1)
        return np.sort(out, axis=-1)   # quantile-loss models can cross

    def _inference(self, rolling=True, return_type="dataframe"):
        """Inference for channel-wise sklearn models.

        Expected attributes:
            self.models[c]      : fitted model for channel c
            self.X_test_list[c] : test features for channel c, shape (N, effective_lags)
            self.y_test_list[c] : test targets for channel c, shape (N, pred_len)

        Returns:
            preds/trues with shape (N, pred_len, n_channels).
        """

        if not hasattr(self, "models") or self.models is None:
            raise ValueError("No fitted channel-wise models found. Please call fit() first.")

        if not hasattr(self, "X_test_list") or not hasattr(self, "y_test_list"):
            raise ValueError("Test data is not prepared. Expected self.X_test_list and self.y_test_list.")

        n_channels = len(self.models)

        if len(self.X_test_list) != n_channels:
            raise ValueError(
                f"X_test_list length ({len(self.X_test_list)}) does not match "
                f"number of models ({n_channels})."
            )

        if len(self.y_test_list) != n_channels:
            raise ValueError(
                f"y_test_list length ({len(self.y_test_list)}) does not match "
                f"number of models ({n_channels})."
            )

        preds_list = []
        trues_list = []

        for c in range(n_channels):
            X_c = self.X_test_list[c]
            y_true_c = self.y_test_list[c]

            y_pred_c = self.models[c].predict(X_c)

            y_pred_c = np.asarray(y_pred_c)
            y_true_c = np.asarray(y_true_c)

            # Ensure each channel prediction has shape (N, pred_len)
            if y_pred_c.ndim == 1:
                y_pred_c = y_pred_c.reshape(-1, 1)

            if y_true_c.ndim == 1:
                y_true_c = y_true_c.reshape(-1, 1)

            if y_pred_c.shape[1] != self.pred_len:
                y_pred_c = y_pred_c.reshape(y_pred_c.shape[0], self.pred_len)

            if y_true_c.shape[1] != self.pred_len:
                y_true_c = y_true_c.reshape(y_true_c.shape[0], self.pred_len)

            if y_pred_c.shape != y_true_c.shape:
                raise ValueError(
                    f"Prediction shape mismatch at channel {c}: "
                    f"y_pred={y_pred_c.shape}, y_true={y_true_c.shape}"
                )

            preds_list.append(y_pred_c)
            trues_list.append(y_true_c)

        # (C, N, H) -> (N, H, C)
        preds = np.stack(preds_list, axis=-1)
        trues = np.stack(trues_list, axis=-1)

        # quantile forecasts (N, H, C, Q)
        q_arr = None
        if self.quantiles:
            q_arr = np.stack([self._predict_quantiles_channel(c, self.X_test_list[c], preds_list[c])
                              for c in range(n_channels)], axis=2)

        # Inverse transform if needed
        if self.scaler and self.inverse and preds.size > 0:
            shape = preds.shape  # (N, H, C)
            N, H, C = shape

            preds_flat = preds.reshape(N * H, C)
            trues_flat = trues.reshape(N * H, C)

            preds = self.scaler.inverse_transform(preds_flat).reshape(shape)
            trues = self.scaler.inverse_transform(trues_flat).reshape(shape)
            if q_arr is not None:
                q_arr = self._inverse_quantiles(q_arr)
        if q_arr is not None:
            q_arr = q_arr.astype(np.float32)
            if rolling:
                self.last_quantile_preds_ = q_arr

        if self.verbose and preds.size > 0:
            logger.debug(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")

        if return_type == "array":
            if rolling:
                return (preds, trues, q_arr) if q_arr is not None else (preds, trues)
            else:
                return (preds, q_arr) if q_arr is not None else preds

        elif return_type == "dataframe":
            if rolling:
                return self._generate_dataframe_rolling_output(preds, trues)
            else:
                return self._generate_dataframe_output(preds, self.future_df_all, q_arr)

        else:
            raise ValueError(f"Unknown return_type: {return_type}. Expected 'array' or 'dataframe'.")

    def _generate_dataframe_output(self, preds, future_df_all, q_arr=None):

        future_df_pred = self.future_df_all.copy()
        future_df_pred['data'] = preds.flatten()
        future_long = future_df_pred
        future_df_pred = long_to_wide(future_df_pred)
        if q_arr is not None:
            future_df_pred = self._with_quantile_columns(future_df_pred, future_long, q_arr)

        return future_df_pred
    
    def _generate_dataframe_rolling_output(self, preds, trues):

        N, H, C = preds.shape
        if getattr(self, "feat_col_name", None) is None:
            self.feat_col_name = [f"f{c}" for c in range(C)]

        P = np.transpose(preds, (0, 2, 1))  # (N, C, H) float32
        T = np.transpose(trues, (0, 2, 1))  # (N, C, H) float32

        pred_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}
        true_data = {"id": self.window_ids_test, "fct": pd.to_datetime(self.fcts_test)}

        for j, name in enumerate(self.feat_col_name):
            pred_data[name] = [P[i, j, :].astype(np.float32).tolist() for i in range(N)]
            true_data[name] = [T[i, j, :].astype(np.float32).tolist() for i in range(N)]

        pred_df = pd.DataFrame(pred_data)
        true_df = pd.DataFrame(true_data)

        return pred_df, true_df

    def predict(self, context_df, return_type="dataframe"):

        try:

            self._prepare_test_data(context_df)
            
            return self._inference(rolling=False,return_type=return_type)

            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise

    
    def rolling_predict(self, data_df, 
                        rolling_strategy=None,
                        return_type="array", 
                        norm=None):
        """
        Generate predictions on test data.
        
        Parameters:
        -----------
        data_df : DataFrame
            Test data for prediction
        return_type : str, default="array"
            Format of the returned predictions
        """
        try:
            self.rolling_strategy = rolling_strategy
            # norm=None: normalise exactly when fit() did (norm enabled and a fitted scaler exists)
            if norm is None:
                norm = bool(getattr(self, "norm", False)) and getattr(self, "scaler", None) is not None
            self.norm = norm

            self._prepare_test_data_rolling(data_df)

            return self._inference(return_type=return_type)

            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def get_feature_importance(self):
        """
        Get feature importance for models that support it.
        Returns a list of (feature_name, importance) tuples.
        """
        if hasattr(self.model, 'estimators_') and hasattr(self.model.estimators_[0], 'feature_importances_'):
            # For MultiOutputRegressor with feature importance
            try:
                # Average feature importance across all estimators
                importances = np.mean([est.feature_importances_ for est in self.model.estimators_], axis=0)
                
                if self.feature_names is not None:
                    result = list(zip(self.feature_names, importances))
                    # Sort by importance
                    return sorted(result, key=lambda x: x[1], reverse=True)
                else:
                    return importances
            except:
                return None
        elif hasattr(self.model, 'feature_importances_'):
            # For single models with feature importance
            importances = self.model.feature_importances_
            
            if self.feature_names is not None:
                result = list(zip(self.feature_names, importances))
                # Sort by importance
                return sorted(result, key=lambda x: x[1], reverse=True)
            else:
                return importances
        elif hasattr(self.model, 'coef_'):
            # For linear models
            coefs = self.model.coef_
            
            if self.feature_names is not None:
                if len(coefs.shape) > 1:
                    # For multi-output models, take the average coefficient
                    avg_coefs = np.mean(np.abs(coefs), axis=0)
                    result = list(zip(self.feature_names, avg_coefs))
                else:
                    result = list(zip(self.feature_names, np.abs(coefs)))
                # Sort by importance
                return sorted(result, key=lambda x: x[1], reverse=True)
            else:
                return np.abs(coefs)
        else:
            return None
    
    def update_model_with_new_data(self, X_new, y_new):
        """
        Explicitly update the model with new observations.
        This can be called separately if not using automatic updates during prediction.
        
        Parameters:
        -----------
        X_new : array-like
            New input features
        y_new : array-like
            New target values
        """
        # Prepare the new data
        X_prepared = self._prepare_features(X_new, is_training=False)
        y_prepared = self._prepare_targets(y_new, for_training=True)
        
        # Update historical data
        if self.historical_X is None:
            self.historical_X = X_prepared
            self.historical_y = y_prepared
        else:
            self.historical_X = np.vstack((self.historical_X, X_prepared))
            self.historical_y = np.vstack((self.historical_y, y_prepared))
        
        # Retrain the model
        self.model.fit(self.historical_X, self.historical_y)
        
        if self.verbose:
            logger.debug(f"Model updated with {len(X_prepared)} new observations. Total historical data: {len(self.historical_X)}")
        
        return self