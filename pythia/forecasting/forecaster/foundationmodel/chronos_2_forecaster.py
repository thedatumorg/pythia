import torch
import pandas as pd
import numpy as np

# from chronos import BaseChronosPipeline
from ...models.chronos.base import BaseChronosPipeline

from ...utils.frame import long_to_wide
from .deeplearning_base import FoundationModelForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("chronos", "chronos_2", "chronos_v2")  # Chronos-2
class ChronosForecaster(FoundationModelForecaster):
    """
    Chronos-2 — Universal zero-shot forecasting model with group attention.

    Overview:
        Chronos-2 is a pretrained, general-purpose time-series forecasting model
        capable of handling **univariate**, **multivariate**, and **covariate-informed**
        forecasting tasks in a purely inference-only (zero-shot) manner.

    Parameters
    ----------
    num_features : int
        Number of input channels (targets + covariates).
    seq_len : int, default=96
        Length of the historical context window.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Not used for Chronos-2 but kept for interface compatibility.
    device : str, optional
        Device name such as "cuda" or "cpu".

    model_config : dict, optional
        Dictionary of Chronos-2 hyperparameters. Supported keys include:
        - model : str  
        - pretrained_path : str  
        - quantile_levels : list  
        - batch_size : int  

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to apply inverse normalization on predictions.
    sampling : str, default='none'
        Strategy for training window sampling (unused in zero-shot inference).
    sampling_rate : float, default=1.0
        Fraction of sampled windows.
    verbose : bool, default=True
        Whether to print logging information during inference.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., Mercado, P., 
           et al. (2025). *Chronos-2: From Univariate to Universal Forecasting.*  
           arXiv:2510.15821.
    """

    _tags = {"python_dependencies": ["datasets", "einops", "transformers"], "capability:probabilistic": True}

    def __init__(self, 
                 num_features,
                 seq_len=96,
                 pred_len=96, 
                 label_len=0,
                 device=None, 
                 model_config=None, 
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 random_state=42):
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len=0
        self.verbose = verbose
        self.device = device
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.model_config = model_config
        self.dataset_config = dataset_config
        self.num_features = num_features

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "chronos",      
            "pretrained_path": "amazon/chronos-2",
            "fcst_type": "point",
            "quantile_levels": [0.5],
            "batch_size": 16,
        }, model_config)
        
        self.freq = self.dataset_config.setdefault("frequency", 't')        
        self.model_config['freq'] = self.freq
        self.fcst_type = self.model_config.setdefault("fcst_type", "point")
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.quantile_levels = self.model_config.setdefault("quantile_levels", [0.5])
        
        self.results = None
        self.predictor = None
        self.scaler = None
        self.historical_data = None
        
        if self.verbose:
            model_name = self.model_config.get('model_name', 'Toto')
            logger.debug(f"Initializing {model_name} forecaster")
            logger.debug(f"Sequence length: {self.seq_len}, Prediction length: {self.pred_len}")
            

    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """prepare train validation split per series id"""

        pass

    def _initialize_model(self):
        """Initialize Chronos pretrained model"""

        model= BaseChronosPipeline.from_pretrained(self.model_config.setdefault("pretrained_path", "amazon/chronos-2"), device_map="cuda" if self.device.type == "cuda" else "cpu")
        

        self.model = model


    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        
        """perform zero-shot forecasting. No need for training"""
        self._initialize_model()
        logger.debug("Initialize TimesFM model for Zero-shot forecasting.")

        return self

    

    def _build_batch_for_timesfm(self, batch_x):
        

        # prepare input series
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.contiguous().permute(0,2,1) # batch_size, n_channels, seq_len

        inputs_batch = batch_x.detach().cpu().numpy()

        return inputs_batch


    def _make_prediction(self, batch_x, with_quantiles=False):
        """Make prediction for a single batch"""

        # reshape back to (batch_size, seq_len, n_channels)
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x_input = self._build_batch_for_timesfm(batch_x)
        # requested quantile levels are added only when quantile forecasts are asked for
        levels = sorted(set(self.quantile_levels) | set(self.quantiles)) if with_quantiles else self.quantile_levels
        
        quantiles, mean = self.model.predict_quantiles(
            batch_x_input, 
            prediction_length=self.pred_len, 
            quantile_levels=levels
        )
        
        # torch output
        if self.fcst_type in ["point", "mean"]:
            output = torch.stack(mean, dim=0).permute(0, 2, 1)
        elif self.fcst_type in ["prob", "probalistic"]:
            output = torch.stack(quantiles, dim=0).permute(0, 2, 1, 3)
        if not with_quantiles:
            return output
        q_all = torch.stack(quantiles, dim=0).permute(0, 2, 1, 3).detach().cpu().numpy()  # (B, H, C, Q)
        q = q_all[..., [levels.index(level) for level in self.quantiles]]
        return output, q


    def predict(self, context_df, return_type="dataframe"):
        """One step prediction across IDs. No rolling."""

        # prepare test dataloader
        test_loader = self._prepare_test_data(context_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        # saving model output and ground truth
        preds = []
        trues = []
        q_preds = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)
                
                logger.debug(f"---Forecasting {i} batch, shape of {batch_x.shape}---")
                
                # batch_x: (batch_size, seq_len, n_channels)
                batch_size, seq_len, n_channels = batch_x.shape
                
                if self.quantiles:
                    outputs, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_preds.append(self._inverse_quantiles(q_out[:, -self.pred_len:]))
                else:
                    outputs = self._make_prediction(batch_x)
                
                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                
                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = self.scaler.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = self.scaler.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)


                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)


        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        q_arr = np.concatenate(q_preds, axis=0).astype(np.float32) if self.quantiles else None
        return_type = return_type.lower()
        if return_type == "array":
            return (preds.astype(np.float32), q_arr) if self.quantiles else preds.astype(np.float32)
        
        elif return_type == "dataframe":

            # prepare prediction df based on previously generated future_df

            future_df_pred = self.future_df_all.copy()
            future_df_pred['data'] = preds.flatten()
            future_df_pred = long_to_wide(future_df_pred)
            if self.quantiles:
                future_df_pred = self._with_quantile_columns(future_df_pred, self.future_df_all, q_arr)
        else:
            assert return_type in ["array", "dataframe"]

        return future_df_pred

    def rolling_predict(self, 
                        data_df, 
                        rolling_strategy=None,
                        norm=None,
                        return_type="array"):
        """Multi step prediction across IDs. Rolling."""

        # load rolling (sampling) strategy
        self.rolling_strategy = rolling_strategy
        # norm=None: normalise exactly when fit() did (norm enabled and a fitted scaler exists)
        if norm is None:
            norm = bool(getattr(self, "norm", False)) and getattr(self, "scaler", None) is not None
        self.norm = norm

        # prepare test dataloader
        test_loader = self._prepare_test_data_rolling(data_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        # saving model output and ground truth
        preds = []
        trues = []
        q_preds = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)

                logger.debug(f"---Forecasting {i} batch, shape of {batch_x.shape}---")
                
                # batch_x: (batch_size, seq_len, n_channels)
                batch_size, seq_len, n_channels = batch_x.shape
                
                if self.quantiles:
                    outputs, q_out = self._make_prediction(batch_x, with_quantiles=True)
                    q_preds.append(self._inverse_quantiles(q_out[:, -self.pred_len:]))
                else:
                    outputs = self._make_prediction(batch_x)
                

                # # check data values 
                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[0,self.label_len:self.label_len+5,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[1,self.label_len:self.label_len+5,:]}")

                outputs = outputs[:, -self.pred_len:, :]
                batch_y = batch_y[:, -self.pred_len:, :]
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                
                if self.scaler and self.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = self.scaler.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = self.scaler.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)


                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)


        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        # print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        if self.verbose and preds.size > 0:
            logger.debug(f"Predictions shape: {preds.shape}, True values shape: {trues.shape}")
        

        if self.quantiles:
            # kept for every return_type, so dataframe callers (the benchmark pipeline) can read it
            self.last_quantile_preds_ = np.concatenate(q_preds, axis=0).astype(np.float32)
        if return_type == "array":
            if self.quantiles:
                return preds.astype(np.float32), trues.astype(np.float32), self.last_quantile_preds_
            return preds.astype(np.float32), trues.astype(np.float32)
        
        elif return_type == "dataframe":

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


