"""
Code adapt from Toto's official implementation: https://github.com/DataDog/toto/tree/main
"""
import gc
import torch
import pandas as pd
import numpy as np

from ...models.toto_utils.data.util.dataset import MaskedTimeseries
from ...models.toto_utils.inference.forecaster import TotoForecaster
from ...models.toto_utils.model.toto import Toto

from .deeplearning_base import FoundationModelForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("toto")
class TotoFMForecaster(FoundationModelForecaster):
    """
    Toto — A foundation model for time series forecasting built from observability data.

    Overview:
        Toto is a decoder-only time series foundation model trained at scale on a
        mixture of observability data, open datasets, and synthetic signals. By
        leveraging large-scale telemetry-style observability streams, Toto captures
        diverse temporal behaviors and supports strong zero-shot and finetuned
        forecasting performance across domains. It produces point forecasts or
        sampled predictions depending on configuration, making it suitable for
        real-world monitoring and operational analytics pipelines.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Historical context window length.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Unused placeholder for compatibility across forecasters.
    device : str, optional
        Device identifier (e.g., "cuda", "cpu").

    model_config : dict, optional
        Dictionary containing model hyperparameters. Valid keys include:
        - model : str  
        - pretrained_path : str  
        - fcst_type : str  
        - num_samples : int  
        - samples_per_batch : int  
        - batch_size : int  

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to apply inverse normalization to outputs.
    sampling : str, default="none"
        Strategy used for temporal sampling.
    sampling_rate : float, default=1.0
        Fraction of windows used when sampling.
    verbose : bool, default=True
        Whether to display progress logs.
    random_state : int, default=42
        Random seed ensuring reproducibility.

    References
    ----------
    .. [1] Cohen, B., Khwaja, E., Doubli, Y., Lemaachi, S., Lettieri, C., Masson, C., Miccinilli, H.,
           Ramé, E., Ren, Q., Rostamizadeh, A., du Terrail, J., Toon, A.-M., Wang, K., Xie, S.,
           Xu, Z., Zhukova, V., Asker, D., Talwalkar, A., & Abou-Amal, O. (2025).
           *This Time is Different: An Observability Perspective on Time Series Foundation Models.*  
           NeurIPS 2025.
    """

    _tags = {"python_dependencies": ["einops", "huggingface-hub", "jaxtyping", "rotary-embedding-torch", "safetensors"], "capability:probabilistic": True}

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
            "model": "Toto",
            "pretrained_path": 'Datadog/Toto-Open-Base-1.0',
            "fcst_type": "point",
            "num_samples": 64,   
            "samples_per_batch": 16,
            "batch_size": 16
        }, model_config)
        
        self.freq = self.dataset_config.setdefault("frequency", 't')        
        self.model_config['freq'] = self.freq

        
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
        """Initialize toto pretrained model"""

        # clean the old model if needed
        if hasattr(self, 'model') and self.model is not None:
            del self.model
        gc.collect()
        torch.cuda.empty_cache()

        # check the model_config
        self.model_config["num_samples"] = self.model_config.get("num_samples", 16)
        self.model_config["samples_per_batch"] = self.model_config.get("samples_per_batch", 16)
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.model_config["pretrained_path"] = self.model_config.get("pretrained_path", "Datadog/Toto-Open-Base-1.0")
        self.model_config["fcst_type"] = self.model_config.get("fcst_type", "point")

        # tune batch size to avoid OOM on large-scale MTS dataset
        if self.num_features > 50 or self.pred_len > 500:
            self.batch_size = min(self.batch_size, 8)
            self.model_config["num_samples"] = min(self.model_config["num_samples"], 8)
            self.model_config["samples_per_batch"] = min(self.model_config["samples_per_batch"], 8)

            if self.num_features * self.pred_len > 50000:
                self.batch_size = min(self.batch_size, 4)
                self.model_config["num_samples"] = min(self.model_config["num_samples"], 4)
                self.model_config["samples_per_batch"] = min(self.model_config["samples_per_batch"], 4)

            if self.verbose:
                logger.info(f"Large number of features ({self.num_features}) or long prediction length ({self.pred_len}) detected. Adjusting batch size to {self.batch_size}, samples per batch to {self.model_config['samples_per_batch']}, and number of samples to {self.model_config['num_samples']} to avoid OOM.", extra={"tag": "model-config"})

        # initialize toto from pretrained path
        toto = Toto.from_pretrained(self.model_config["pretrained_path"])
        toto.to(self.device)

        # Optionally enable Torch's JIT compilation to speed up inference. This is mainly
        # helpful if you want to perform repeated inference, as the JIT compilation can
        # take time to wrm up.
        toto.compile()

        self.model = TotoForecaster(toto.model)


    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        
        """perform zero-shot forecasting. No need for training"""
        self._initialize_model()
        logger.debug("Initialize model for Zero-shot forecasting.")

        return self

    

    def _build_batch_for_toto(self, batch_x):
        

        # prepare input series
        batch_size, seq_len, n_channels = batch_x.shape
        batch_x = batch_x.contiguous().permute(0,2,1) # batch_size, n_channels, seq_len

        # prepare timestamp
        # placeholder for toto (not used in inference according to toto's doc)
        timestamp_seconds = torch.arange(seq_len, device=self.device, dtype=torch.long).view(1,1,seq_len).expand(batch_size,n_channels,seq_len)
        time_interval_seconds = torch.full((batch_size,n_channels), 1, dtype=torch.long, device=self.device)

        # prepare padding and id
        padding_mask=torch.full_like(batch_x, True, dtype=torch.bool)
        id_mask=torch.zeros_like(batch_x)

        # build masked time series input required by toto
        inputs_batch = MaskedTimeseries(
            series=batch_x,
            padding_mask=padding_mask,
            id_mask=id_mask,
            timestamp_seconds=timestamp_seconds,
            time_interval_seconds=time_interval_seconds,
        )

        return inputs_batch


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
                

                batch_x_masked_input = self._build_batch_for_toto(batch_x)
                
                prediction = self.model.forecast(
                    batch_x_masked_input,
                    # We can set any number of timesteps into the future that we'd like to forecast. Because Toto is an autoregressive model,
                    # the inference time will be longer for longer forecasts. 
                    prediction_length=self.pred_len,
                    # TOTOForecaster draws samples from a predicted parametric distribution. The more samples, the more stable and accurate the prediction.
                    # This is especially important if you care about accurate prediction intervals in the tails.
                    # Toto's evaluations were performed using 256 samples. Set this according to your compute budget.
                    num_samples=self.model_config["num_samples"],
                    # TOTOForecaster also handles batching the samples in order to control memory usage.
                    # Set samples_per_batch as high as you can without getting OOMs for maximum performance.
                    # If you're doing batch inference, the effective batch size sent to the model is (batch_size x samples_per_batch).
                    # In this notebook, we're doing unbatched inference, so the effective batch size is samples_per_batch.
                    samples_per_batch=self.model_config["samples_per_batch"],
                    # KV cache should significantly speed up inference, and in most cases should reduce memory usage too.
                    use_kv_cache=True,
                )


                # # check data values 
                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[0,self.label_len:self.label_len+5,:]}")
                #     print(f"batch_y (top5): {batch_y.shape} | {batch_y[1,self.label_len:self.label_len+5,:]}")

                
                outputs = self._fetch_result(prediction, fcst_type=self.model_config["fcst_type"])
                if self.quantiles:
                    # quantiles of the forecast samples (B, D, H, S) -> (B, H, D, Q)
                    q_out = self._quantiles_from_samples(prediction.samples.detach().float().cpu().numpy(), axis=-1)
                    q_preds.append(self._inverse_quantiles(np.transpose(q_out, (0, 2, 1, 3))[:, -self.pred_len:]))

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


    def _fetch_result(self, prediction, fcst_type='point'):
        """Fetch the forecasting result from the model output. Point or Probalistic Forecasting."""

        if fcst_type in ["point", "median"]:

            output = prediction.median
            output = output.permute(0,2,1)

        elif fcst_type == ["prob", "probalistic"]:

            qcols = [prediction.samples.quantile(q).permute(0,2,1) for q in np.linspace(0.1,0.9,9)]
        else:
            raise ValueError(f"Currently not support {fcst_type} forecasting type. Only support point forecasting or probalistic forecasting, e.g., 'fcst_type' in ['median', 'point', 'prob', 'probalistic'].")

        return output

    def predict(self, context_df, return_type="dataframe"):
        """Forecast ``pred_len`` steps after the end of ``context_df`` (per series id).

        This model's inference is implemented in :meth:`rolling_predict`; see
        :meth:`BaseForecaster._predict_via_rolling`.
        """
        return self._predict_via_rolling(context_df, return_type=return_type)

