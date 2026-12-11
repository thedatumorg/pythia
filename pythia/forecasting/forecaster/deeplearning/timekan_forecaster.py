import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from types import SimpleNamespace


from .deeplearning_base import DeepLearningForecaster
from ..base import register
from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset
from ...utils.frame import wide_to_long, detect_format
import logging

logger = logging.getLogger(__name__)

@register("timekan", "time_kan")
class TimeKANForecaster(DeepLearningForecaster):

    """
    TimeKAN — Kolmogorov-Arnold-Network-based multi-frequency forecaster.

    Overview:
        Decomposes the series into frequency bands through repeated down-sampling
        (``down_sampling_layers``, ``down_sampling_window``) and models each band with KAN layers using
        learnable polynomial activations (``begin_order``), then recombines them for the forecast.

    Parameters
    ----------
    num_features : int, optional
        Number of channels per series.
    seq_len : int, default=96
        Length of the input (look-back) window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Length of the decoder start-token segment; unused by models without a decoder.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - freq ["h"]
        - task_name ["long_term_forecast"]
        - d_model [128]
        - e_layers [2]
        - dropout [0.1]
        - embed ["timeF"]
        - use_norm [1]
        - moving_avg [25]
        - down_sampling_window [2]
        - down_sampling_layers [2]
        - channel_independence [1]
        - use_future_temporal_feature [False]
        - begin_order [3]
        - learning_rate [1e-3]
        - num_epochs [10]
        - batch_size [16]
        - patience [3]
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
    def __init__(
        self,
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
        random_state=42,
    ):
        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config or {}

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "timekan",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "patience": 3,
            "e_layers": 2,
            "d_model": 128,
            "dropout": 0.1,
            "embed": "timeF",
            "freq": "h",
            "use_norm": 1,
            "moving_avg": 25,
            "down_sampling_window": 2,
            "down_sampling_layers": 2,
            "channel_independence": 1,
            "use_future_temporal_feature": False,
            "begin_order": 3,
        }, model_config)

        if "frequency" in self.dataset_config:
            self.model_config["freq"] = self.dataset_config["frequency"]

        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _initialize_model(self):
        from ...models.TimeKAN import Model

        configs = SimpleNamespace(
            task_name=self.model_config.get("task_name", "long_term_forecast"),
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config.get("d_model", 128),
            e_layers=self.model_config.get("e_layers", 2),
            dropout=self.model_config.get("dropout", 0.1),
            embed=self.model_config.get("embed", "timeF"),
            freq=self.model_config.get("freq", "h"),
            use_norm=self.model_config.get("use_norm", 1),
            moving_avg=self.model_config.get("moving_avg", 25),
            down_sampling_window=self.model_config.get("down_sampling_window", 2),
            down_sampling_layers=self.model_config.get("down_sampling_layers", 2),
            channel_independence=self.model_config.get("channel_independence", 1),
            use_future_temporal_feature=self.model_config.get("use_future_temporal_feature", False),
            begin_order=self.model_config.get("begin_order", 3),
            device=self.device,
        )

        model = Model(configs).to(self.device)

        self.learning_rate = self.model_config.setdefault("learning_rate", 1e-3)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.model_config.setdefault("freq", "h")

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
        self.batch_size_new = self.batch_size
        if self.num_features >= 100:
            self.batch_size_new = min(self.batch_size, 8) 
        elif self.num_features >= 50:
            self.batch_size_new = min(self.batch_size, 16)
        elif self.num_features >= 25:
            self.batch_size_new = min(self.batch_size, 24)
        # check the combined effect of num_features and pred_len on input size, and adjust batch size accordingly
        if self.num_features * self.pred_len >= 40000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 2) # instead of 4
        elif self.num_features * self.pred_len >= 20000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 4) # instead of 8
        elif self.num_features * self.pred_len >= 5000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 8) # instead of 16
        
        if self.batch_size_new != self.batch_size:
            logger.warning(f"Warning: Adjusting batch size from {self.batch_size} to {self.batch_size_new} to avoid OOM.")
            self.batch_size = self.batch_size_new
        
        
        train_loader = DataLoader(train_dataset, 
                                  batch_size=self.batch_size, 
                                  shuffle=True,
                                  drop_last=False)
        val_loader = DataLoader(val_dataset, 
                                batch_size=self.batch_size, 
                                shuffle=False,
                                drop_last=False)

        return train_loader, val_loader
