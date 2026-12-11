import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ...models.momentfm.moment import MOMENTPipeline

from ..base import register
from .deeplearning_base import FoundationModelForecaster
from ...data.dataset import DeepLearningTimeSeriesDataset
from ...data.data_utils import split_time
from ...utils.frame import wide_to_long, detect_format
import logging

logger = logging.getLogger(__name__)

TARGET_SEQ_LEN = 512  # MOMENT model expects input length of 512

class MOMENTAdapter(nn.Module):
    def __init__(self, moment_model: MOMENTPipeline, pred_len: int):
        super().__init__()
        self.moment = moment_model
        self.pred_len = pred_len
        self.target_len = TARGET_SEQ_LEN

    def forward(self, x_enc: torch.Tensor, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: (B, L, C)
        B, L, C = x_enc.shape
        if L < self.target_len:
            # when input length is less than target_len, pad zeros at the beginning
            pad_len = self.target_len - L
            pad_zeros = torch.zeros(B, pad_len, C, device=x_enc.device, dtype=x_enc.dtype)
            x_enc = torch.cat([pad_zeros, x_enc], dim=1)
            valid_len = L
        else:
            # when input length is greater than target_len, truncate the beginning
            x_enc = x_enc[:, -self.target_len:, :]
            valid_len = self.target_len
        input_mask = torch.zeros(B, self.target_len, dtype=torch.bool, device=x_enc.device)
        input_mask[:, :valid_len] = True
        x_enc_bcl = x_enc.permute(0, 2, 1).contiguous()
        out = self.moment.forecast(x_enc=x_enc_bcl, input_mask=input_mask).forecast
        out = torch.as_tensor(out, device=x_enc.device)
        if out.ndim == 3 and out.shape[1] == C:
            out = out.permute(0, 2, 1).contiguous()

        return out[:, : self.pred_len, :]


@register("moment")
class MOMENTForecaster(FoundationModelForecaster):
    """
    MOMENT — Open time-series foundation model for universal forecasting.

    MOMENT is a family of open-source time-series foundation models designed to
    deliver strong zero-shot and finetuned performance across diverse forecasting
    tasks.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of historical context window.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Conditioning length used by certain decoder variants.
    device : str, optional
        Device name, e.g., "cuda" or "cpu".
    model_config : dict, optional
        Dictionary of MOMENT hyperparameters. Supported keys include:

        - ``model`` (str): Model name or identifier.
        - ``task_name`` (str): The specific task (e.g., forecasting).
        - ``num_epochs`` (int): Number of training iterations.
        - ``learning_rate`` (float): Optimizer learning rate.
        - ``batch_size`` (int): Training batch size.
        - ``patch_len`` (int): Length of patches for tokenization.
        - ``stride`` (int): Stride between patches.

        Refer to ``pythia.forecasting.default_model_config(name)`` for examples.
    dataset_config : dict, optional
        Dataset configuration containing keys such as:

        - ``dataset`` (str): Dataset name or identifier.
        - ``frequency`` (str): Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to apply inverse normalization on predictions.
    sampling : str, default="none"
        Training window sampling strategy.
    sampling_rate : float, default=1.0
        Ratio of sampled training windows.
    verbose : bool, default=True
        Whether to print training logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Goswami, M., Szafer, K., Choudhry, A., Cai, Y., Li, S., & Dubrawski, A. (2024).
           "MOMENT: A Family of Open Time-series Foundation Models."
           International Conference on Machine Learning (ICML).
    """

    _tags = {"python_dependencies": ["huggingface-hub", "transformers"]}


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

        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state

        # Device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "moment",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 1e-3,
            "batch_size": 32,
            "patch_len": 16,
            "stride": 16,
            "transformer_backbone": "google/flan-t5-base",
            "transformer_type": "encoder_only",
            "enable_gradient_checkpointing": True,
            "randomly_initialize_backbone": False,
            "patch_dropout": 0.1,
            "add_positional_embedding": True,
            "value_embedding_bias": False,
            "orth_gain": 1.41,
            "head_dropout": 0.1,
            "revin_affine": False,
            "mask_ratio": 0.0,
            "freeze_embedder": False,
            "freeze_encoder": False,
            "freeze_head": False,
        }, model_config)
        self.dataset_config = dataset_config or {}
        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        # Initialize
        self.model = self._initialize_model()

    def _initialize_model(self):
        """
        Create and initialize the MOMENT model instance, then wrap with MOMENTAdapter.
        """

        backbone: MOMENTPipeline = MOMENTPipeline.from_pretrained(
            "AutonLab/MOMENT-1-large", 
            model_kwargs={
                'task_name': "forecasting",
                'forecast_horizon': self.pred_len,
                'head_dropout': 0.1,
                'weight_decay': 0,
                'patch_len': self.model_config.setdefault("patch_len", 8),
                'stride': self.model_config.setdefault("stride", 8),
                'freeze_encoder': True, # Freeze the patch embedding layer
                'freeze_embedder': True, # Freeze the transformer encoder
                'freeze_head': False, # The linear forecasting head must be trained
            },
        )
        backbone.init()
        backbone = backbone.to(self.device)
        model = MOMENTAdapter(backbone, pred_len=self.pred_len).to(self.device)
        self.learning_rate = self.model_config.setdefault("learning_rate", 1e-3)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 'h')
        self.scaler = None
        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
        return model


    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """prepare train validation split per series id"""


        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")


        X_list_train, y_list_train, Xm_list_train, ym_list_train, fcts_list_train, win_ids_train = [], [], [], [], [], []
        X_list_val, y_list_val, Xm_list_val, ym_list_val, fcts_list_val, win_ids_val = [], [], [], [], [], []

        few_shot_rate = float(self.model_config.get("few_shot_rate", 1.0))

        # tune seq_len for MOMENT model
        lengths = data_df.groupby(id_col)["date"].nunique()
        min_len = lengths.min()
        if min_len > TARGET_SEQ_LEN + 2 * self.pred_len:
            self.seq_len = TARGET_SEQ_LEN
            logger.debug(f"Setting seq_len to {TARGET_SEQ_LEN} for MOMENT model on long series.")

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            train_df, val_df = split_time(df_sid, 
                                          ratio=val_ratio, 
                                          seq_len=self.seq_len)
            
            if len(train_df) < self.seq_len + self.pred_len:
                raise ValueError("Not enough data for training.")
            if len(val_df) < self.seq_len + self.pred_len: 
                raise ValueError("Not enough data for validation.")
            

            train_set = DeepLearningTimeSeriesDataset(data_df=train_df,
                                                    seq_length=self.seq_len,
                                                    label_length=self.label_len, 
                                                    pred_length=self.pred_len,
                                                    norm=self.norm,
                                                    freq=self.freq)
        
            X_train, y_train, X_mark_train, y_mark_train, fcts_train, scaler = train_set.get_data()

            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy_train", None) is not None:
                X_train = self.rolling_strategy_train.sample(X_train)
                y_train = self.rolling_strategy_train.sample(y_train)
                X_mark_train = self.rolling_strategy_train.sample(X_mark_train)
                y_mark_train = self.rolling_strategy_train.sample(y_mark_train)
                fcts_train = self.rolling_strategy_train.sample(fcts_train)

            # few shot sampling (to be applied after rolling sampling to avoid mismatching other models' training protocols)
            if few_shot_rate < 1.0 and len(X_train) > 100:  # only apply if few_shot_rate < 1 and there are enough samples

                num_samples = len(X_train)
                assert num_samples == len(y_train) == len(X_mark_train) == len(y_mark_train) == len(fcts_train), "Data length mismatch for few shot sampling."
                
                few_shot_interval = max(1, int(1.0 / few_shot_rate))
                indices = np.arange(0, num_samples, few_shot_interval)

                X_train = X_train[indices]
                y_train = y_train[indices]
                X_mark_train = X_mark_train[indices]
                y_mark_train = y_mark_train[indices]
                fcts_train = fcts_train[indices]

                assert len(X_train) > 0, "Few shot sampling resulted in empty training data. Please adjust few_shot_rate."

            X_list_train.append(X_train)
            y_list_train.append(y_train)
            Xm_list_train.append(X_mark_train)
            ym_list_train.append(y_mark_train)
            fcts_list_train.append(fcts_train)

            val_set = DeepLearningTimeSeriesDataset(data_df=val_df,
                                                seq_length=self.seq_len, 
                                                label_length=self.label_len,
                                                pred_length=self.pred_len,
                                                scaler=self.scaler,
                                                norm=self.norm,
                                                freq=self.freq
                                                )
        
        
        
            X_val, y_val, X_mark_val, y_mark_val, fcts_val,  _ = val_set.get_data()

            if getattr(self, "rolling_strategy_train", None) is not None:
                X_val = self.rolling_strategy_train.sample(X_val)
                y_val = self.rolling_strategy_train.sample(y_val)
                X_mark_val = self.rolling_strategy_train.sample(X_mark_val)
                y_mark_val = self.rolling_strategy_train.sample(y_mark_val)
                fcts_val = self.rolling_strategy_train.sample(fcts_val)

            X_list_val.append(X_val)
            y_list_val.append(y_val)
            Xm_list_val.append(X_mark_val)
            ym_list_val.append(y_mark_val)
            fcts_list_val.append(fcts_val)

        # concatenate across sid
        self.X_train = np.concatenate(X_list_train, axis=0)
        self.y_train = np.concatenate(y_list_train, axis=0)
        self.X_mark_train = np.concatenate(Xm_list_train, axis=0)
        self.y_mark_train = np.concatenate(ym_list_train, axis=0)
        self.fcts_train = np.concatenate(fcts_list_train, axis=0)

        self.X_val = np.concatenate(X_list_val, axis=0)
        self.y_val = np.concatenate(y_list_val, axis=0)
        self.X_mark_val = np.concatenate(Xm_list_val, axis=0)
        self.y_mark_val = np.concatenate(ym_list_val, axis=0)
        self.fcts_val = np.concatenate(fcts_list_val, axis=0)
        
        self.scaler = scaler # TODO: fix in the future (scaler should be different across sid)


        train_dataset = TensorDataset(torch.tensor(self.X_train).float(), 
                                      torch.tensor(self.y_train).float(),
                                      torch.tensor(self.X_mark_train).float(), 
                                      torch.tensor(self.y_mark_train).float()
                                      )
        val_dataset = TensorDataset(torch.tensor(self.X_val).float(), 
                                    torch.tensor(self.y_val).float(),
                                    torch.tensor(self.X_mark_val).float(), 
                                    torch.tensor(self.y_mark_val).float()
                                    )
        
        # check batch size to avoid OOM on large-scale multivarite data
        self._update_batch_size()
        
        train_loader = DataLoader(train_dataset, 
                                  batch_size=self.batch_size, 
                                  shuffle=True,
                                  drop_last=False)
        val_loader = DataLoader(val_dataset, 
                                batch_size=self.batch_size, 
                                shuffle=False,
                                drop_last=False)
        

        return train_loader, val_loader