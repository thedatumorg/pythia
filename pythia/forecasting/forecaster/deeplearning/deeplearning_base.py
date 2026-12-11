import torch
import torch.nn as nn
import torch.optim as optim
import time
import copy
import numpy as np
import pandas as pd

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset

from ..base import BaseForecaster
from ...loss.losses import ForecastLoss, build_point_loss, build_quantile_loss
from ...layers.quantile_head import QuantileForecastModel, QuantileHead

from ...utils.frame import long_to_wide, wide_to_long, detect_format
import logging
from ...utils.logger import progress_bar

logger = logging.getLogger(__name__)

class DeepLearningForecaster(BaseForecaster):
    """
    Base class for the deep-learning forecasters (PyTorch).

    Overview:
        Implements the shared training loop (Adam, early stopping on a validation split, learning-rate
        schedule), sliding-window datasets, normalisation, ``predict`` and ``rolling_predict``. Concrete
        models implement ``_initialize_model`` to build their ``torch.nn.Module``.

    Parameters
    ----------
    seq_len : int, default=96
        Length of the input (look-back) window.
    label_len : int, default=0
        Length of the decoder start-token segment; unused by models without a decoder.
    pred_len : int, default=96
        Forecast horizon.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - task_name
        - d_model
        - d_ff
        - num_layers
        - dropout
        - embed
        - top_k
        - num_kernels
        - learning_rate [0.001]
        - num_epochs [1]
        - batch_size [1]
        - patience [3]
        - loss ["mse"]: point-forecast loss, one of ``loss.losses.POINT_LOSSES`` or a callable
        - loss_kwargs [{}]: keyword arguments of the point loss, e.g. ``{"delta": 1.0}`` for huber
        - quantile_loss ["pinball"]: quantile loss (only with ``quantiles``), a name or a callable
        - quantile_loss_weight [1.0]: training loss = loss + weight * quantile_loss
        - quantile_head [{}]: ``hidden`` [64], ``dropout`` [0.0], ``learning_rate`` [1e-3] (follows the
          same schedule as ``learning_rate``), ``mode`` ["detach"]: "detach" keeps the quantile loss
          away from the backbone (point forecasts identical to a model without quantiles);
          "joint" trains backbone and head together (the quantile loss also shapes the point forecast)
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

    _tags = {"family": "deep_learning", "requires_torch": True, "python_dependencies": ["torch"],
             "capability:probabilistic": True}  # quantile head on top of the backbone (quantiles=[...])

    def __init__(self, 
                 seq_len=96,
                 label_len=0,
                 pred_len=96, 
                 device=None, 
                 model_config=None, 
                 dataset_config=None,
                 inverse=False,
                 sampling="none",
                 sampling_rate=1.0,
                 verbose=True,
                 random_state=42):
        """
        Initialize the forecaster with dataset, model, and training parameters.
        
        Parameters:
        -----------
        seq_len: int
            sequence length
        pred_len: int
            prediction length (horizon)
        label_len: int
            label length (for encoder-decoder model)
        device : str or torch.device
            Computing device to use
        model_config : dict
            Configuration parameters for model initialization
        dataset_config : dict
            Configuration from dataset (e.g., dataset statistics)
        verbose : bool
            Whether to print progress information
        """
        
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "DLinear",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,                    
            "d_ff": 32, 
            "e_layers": 2, 
            "d_layers": 1,   
            "factor": 3, 
            "batch_size": 32,
            "moving_avg": 25
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TimesNet import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            enc_in=self.dataset_config["num_features"],
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["num_layers"],
            dropout=self.model_config["dropout"],
            embed=self.model_config["embed"],
            freq=self.dataset_config["frequency"],
            top_k=self.model_config["top_k"],
            num_kernels=self.model_config["num_kernels"],
            c_out=self.dataset_config["num_features"]
        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    
    def _preprocess_batch(self, batch_x):
        """Add feature dimension to input if needed."""
        # If model requires a feature dimension for input
        if hasattr(self.model, 'input_size') and self.model.input_size > 0:
            if batch_x.dim() == 2:  # [batch_size, seq_length]
                batch_x = batch_x.unsqueeze(2)  # [batch_size, seq_length, input_size=1]
        return batch_x
    

    def _apply_hardware_acceleration(self, model: nn.Module) -> nn.Module:
        """
        Safely applies hardware-specific accelerations (e.g., TF32 for Ampere+ GPUs).
    
        Usage: self.model = self._apply_hardware_acceleration(self.model)
        """
        if self.device.type == 'cuda':
            # Retrieve the compute capability of the current GPU (Major, Minor)
            # V100 -> 7.x (Volta), A100 -> 8.x (Ampere)
            capability = torch.cuda.get_device_capability(self.device)
            major_version = capability[0]
            
            # TensorFloat-32 (TF32) is only supported on Ampere architectures and newer
            if major_version >= 8:
                # Enables TF32 for matrix multiplications: massive speedup without code changes
                torch.set_float32_matmul_precision('high')
                if getattr(self, "verbose", False):
                    logger.debug(f"Detected Ampere+ GPU (Compute {major_version}.x). TF32 enabled.")
            else:
                # Safely fallback to standard FP32 for V100/Turing GPUs
                if getattr(self, "verbose", False):
                    logger.debug(f"Detected Volta/Turing GPU (Compute {major_version}.x). TF32 skipped.")
                    
        return model
    

    # -------------------------
    # loss and quantile head
    # -------------------------
    def _build_criterion(self):
        """Training loss from model_config: ``loss`` (point) and, with quantiles, ``quantile_loss``."""
        mc = self.model_config
        point_loss = build_point_loss(mc.get("loss", "mse"), **(mc.get("loss_kwargs") or {}))
        if not getattr(self, "quantiles", None):
            return ForecastLoss(point_loss)
        quantile_loss = build_quantile_loss(mc.get("quantile_loss", "pinball"), quantiles=self.quantiles)
        return ForecastLoss(point_loss, quantile_loss, mc.get("quantile_loss_weight", 1.0)).to(self.device)

    def _quantile_head_config(self):
        return {"hidden": 64, "dropout": 0.0, "mode": "detach", "learning_rate": 1e-3,
                **(self.model_config.get("quantile_head") or {})}

    def _make_optimizer(self):
        """Adam over the model; a quantile head gets its own learning rate (quantile_head.learning_rate).

        Each parameter group stores its learning rate relative to ``learning_rate`` (``lr_scale``), so
        the learning-rate schedule scales every group the same way.
        """
        if not isinstance(self.model, QuantileForecastModel):
            return optim.Adam(self.model.parameters(), lr=self.learning_rate)
        head_lr = float(self._quantile_head_config()["learning_rate"])
        return optim.Adam([
            {"params": self.model.backbone.parameters(), "lr": self.learning_rate, "lr_scale": 1.0},
            {"params": self.model.head.parameters(), "lr": head_lr, "lr_scale": head_lr / self.learning_rate},
        ])

    def _attach_quantile_head(self):
        """Wrap ``self.model`` with a :class:`QuantileHead` when quantile forecasts are requested."""
        if not getattr(self, "quantiles", None) or isinstance(self.model, QuantileForecastModel):
            return
        cfg = self._quantile_head_config()
        if cfg["mode"] not in ("joint", "detach"):
            raise ValueError(f"quantile_head mode must be 'joint' or 'detach', got {cfg['mode']!r}")
        # the head's random init must not consume the global RNG stream: the backbone then sees the
        # same batches as without quantiles (in "detach" mode its point forecast is unchanged)
        # (the head is built on the CPU; torch.manual_seed would also reseed the GPUs, which fork_rng(devices=[]) does not restore)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.random_state)
            head = QuantileHead(self.seq_len, self.pred_len, len(self.quantiles),
                                hidden=cfg["hidden"], dropout=cfg["dropout"])
        self.model = QuantileForecastModel(self.model, head, self.pred_len,
                                           detach_point=cfg["mode"] == "detach").to(self.device)

    def _forward_batch(self, model, batch_x, batch_y, batch_x_mark, batch_y_mark, *extra):
        """One forward pass: the point forecast (B, H, C), or ``(point, quantiles)`` with a quantile head.

        ``extra`` holds any further tensors a subclass's loaders yield (e.g. CycleNet's cycle index);
        subclasses that need them override this method.
        """
        dec_inp = self._decoder_input(batch_y)
        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if isinstance(outputs, tuple):
            return outputs
        return outputs[:, -self.pred_len:, :]

    def _decoder_input(self, batch_y):
        """Decoder input: the last ``label_len`` known steps followed by zeros for the horizon."""
        dec_inp = torch.zeros_like(batch_y[:, -self.pred_len:, :]).float()
        return torch.cat([batch_y[:, :self.label_len, :], dec_inp], dim=1).float().to(self.device)

    def fit(self, data_df, val_ratio=0.25, norm=True, rolling_strategy=None):
        """Fit the model given the training data (pd.DataFrame)"""

        if not hasattr(self, "lradj_type"):
            self.lradj_type = "type1"

        if rolling_strategy is not None:
            self.rolling_strategy_train = rolling_strategy

        self._attach_quantile_head()

        # check if hardware acceleration is applicable and apply if so
        self.model = self._apply_hardware_acceleration(self.model)

        self.norm = norm
        # split into training and validation set
        train_loader, val_loader = self._prepare_train_val_data(data_df, val_ratio=val_ratio)

        self.train_loader, self.val_loader = train_loader, val_loader

        criterion = self._build_criterion()
        optimizer = self._make_optimizer()
        
        best_val_loss = float('inf')
        best_model = None
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        start_time = time.time()

        logger.info(f"train shape: {self.X_train.shape} | val shape: {self.X_val.shape}", extra={"tag": "train"})

        # delete large training data from memory to save space (already loaded in DataLoader)
        del self.X_train, self.y_train, self.X_mark_train, self.y_mark_train
        del self.X_val, self.y_val, self.X_mark_val, self.y_mark_val
        
        # self.num_epochs = 1 # FIXME: testing purpose, set to 1 epoch
        
        for epoch in range(self.num_epochs):
            # Training
            train_loss = self._train_epoch(self.model, train_loader, optimizer, criterion)

            train_losses.append(train_loss)
            
            # Validation
            val_loss = self._validate_epoch(self.model, val_loader, criterion)
            val_losses.append(val_loss)
            
            if self.verbose and (epoch % 1 == 0 or epoch == self.num_epochs - 1):
                logger.info(f"Epoch {epoch+1}/{self.num_epochs} {progress_bar(epoch + 1, self.num_epochs)} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | {(time.time()-start_time) / (epoch+1):.2f}s/epoch", extra={"tag": "train"})
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # best_model = self.model.state_dict().copy() # shallow copy will cause bug
                best_model = copy.deepcopy(self.model.state_dict()) 
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    if self.verbose:
                        logger.info(f"Early stopping at epoch {epoch+1}", extra={"tag": "train"})
                    break

            self._adjust_learning_rate(optimizer=optimizer, 
                                       epoch=epoch+1, 
                                       learning_rate=self.learning_rate,
                                       lradj_type=self.lradj_type)
            
        training_time = time.time() - start_time
        
        if self.verbose:
            logger.debug(f"Training completed in {training_time:.2f} seconds")
        
        # Load best model
        if best_model is not None:
            self.model.load_state_dict(best_model)
        else:
            # All val_loss were nan, keep the current model state (last epoch's weights)
            logger.warning("⚠️ Warning: No valid best model found (all val_loss were nan). Using last epoch's weights.")
        
        self.training_log = {
            'model': self.model,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'training_time': training_time,
            'epochs_trained': epoch + 1,
            'best_val_loss': best_val_loss
        }

        return 
    
    def _update_batch_size(self):
        """Check batch size and adjust if necessary to avoid OOM on large-scale multivariate data."""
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
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 4)
        elif self.num_features * self.pred_len >= 20000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 8)
        elif self.num_features * self.pred_len >= 5000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 16)
        
        if self.batch_size_new != self.batch_size:
            logger.warning(f"Warning: Adjusting batch size from {self.batch_size} to {self.batch_size_new} to avoid OOM.")
            self.batch_size = self.batch_size_new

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


        X_list, y_list, Xm_list, ym_list, fcts_list, win_ids = [], [], [], [], [], []

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # generate sequence (sliding window w/ stride=1)
            test_set = DeepLearningTimeSeriesDataset(
                data_df=df_sid,
                seq_length=self.seq_len,
                label_length=self.label_len,
                pred_length=self.pred_len,
                scaler=self.scaler,                  # if you normalized beforehand, pass per-id scaler as needed
                sampling="none",                     # sampling is handled by rolling_strategy below
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
                freq=self.freq,
            )
            X_i, y_i, Xm_i, ym_i, fcts_i, _ = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self.feat_col_name = test_set.get_feature_col_name()

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy", None) is not None:
                X_i = self.rolling_strategy.sample(X_i)
                y_i = self.rolling_strategy.sample(y_i)
                Xm_i = self.rolling_strategy.sample(Xm_i)
                ym_i = self.rolling_strategy.sample(ym_i)
                fcts_i = self.rolling_strategy.sample(fcts_i)

            X_list.append(X_i)
            y_list.append(y_i)
            Xm_list.append(Xm_i)
            ym_list.append(ym_i)
            fcts_list.append(fcts_i)
            win_ids.extend([sid] * len(X_i))

        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.X_mark_test = np.concatenate(Xm_list, axis=0)
        self.y_mark_test = np.concatenate(ym_list, axis=0)
        self.fcts_test = np.concatenate(fcts_list, axis=0)
        self.window_ids_test = np.array(win_ids)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
            torch.tensor(self.X_mark_test).float(),
            torch.tensor(self.y_mark_test).float(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        return test_loader
    
    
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

        X_list, y_list, Xm_list, ym_list, fcts_list, win_ids = [], [], [], [], [], []
        future_dfs = []
        
        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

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
            future_dfs.append(future_df_sid)

            # append and sort (id, date, cols)
            df_sid_ext = (
                pd.concat([df_sid, future_df_sid], ignore_index=True)
                .sort_values(["id", "date", "cols"], kind="stable")
                .reset_index(drop=True)
            )

            # generate sequence (sliding window w/ stride=1)
            test_set = DeepLearningTimeSeriesDataset(
                data_df=df_sid_ext,
                seq_length=self.seq_len,
                label_length=self.label_len,
                pred_length=self.pred_len,
                scaler=self.scaler,                  
                sampling="none",                 
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
                freq=self.freq,
            )
            X_i, y_i, Xm_i, ym_i, fcts_i, _ = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self.feat_col_name = test_set.get_feature_col_name()

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            if len(X_i[-1]) < self.seq_len:
                raise ValueError(f"Test data sequences are not long enough ({len(X_i[-1])}) compared with seq_len={self.seq_len}.")

            # non-rolling, fetch the last window
            X_list.append([X_i[-1]])
            y_list.append([y_i[-1]])
            Xm_list.append([Xm_i[-1]])
            ym_list.append([ym_i[-1]])
            fcts_list.append([fcts_i[-1]])
            win_ids.extend([sid])

            
        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.X_mark_test = np.concatenate(Xm_list, axis=0)
        self.y_mark_test = np.concatenate(ym_list, axis=0)
        self.fcts_test = np.array(fcts_list)
        self.window_ids_test = np.array(win_ids)
        
        # concatenate all future dfs
        self.future_df_all = pd.concat(future_dfs, ignore_index=True)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
            torch.tensor(self.X_mark_test).float(),
            torch.tensor(self.y_mark_test).float(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        return test_loader


    def _train_epoch(self, model, train_loader, optimizer, criterion):
        """Train the model for one epoch."""
        model.train()
        epoch_loss = 0
        
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *extra) in enumerate(train_loader):

            # batch_x shape: [batch_size, seq_len, n_vars]
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)
            batch_x = self._preprocess_batch(batch_x)
            
            optimizer.zero_grad()

            # if i == 0:
            #     print(f"train 0: ")
            #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
            #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

            #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
            #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")

            outputs = self._forward_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark, *extra)
            batch_y = batch_y[:, -self.pred_len:, :].to(self.device)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()            
        
        return epoch_loss / len(train_loader)

    
    def _validate_epoch(self, model, val_loader, criterion):
        """Validate the model for one epoch."""
        model.eval()
        epoch_loss = 0
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *extra) in enumerate(val_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device)
                batch_x = self._preprocess_batch(batch_x)

                # if i == 0:
                #     print(f"validate 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                
                outputs = self._forward_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark, *extra)
                batch_y = batch_y[:, -self.pred_len:, :].to(self.device)
                loss = criterion(outputs, batch_y)
                epoch_loss += loss.item()


        
        return epoch_loss / len(val_loader)
    
    def predict(self, context_df, return_type="dataframe"):
        """One step prediction across IDs. No rolling."""

        # prepare test dataloader
        test_loader = self._prepare_test_data(context_df)

        logger.debug(f"X_test: {self.X_test.shape} | y_test: {self.y_test.shape} | X_mark_test: {self.X_mark_test.shape} | y_mark_test: {self.y_mark_test.shape} | fcts: {self.fcts_test.shape} | win_ids: {self.window_ids_test.shape}")

        # set model to evaluation mode
        self.model.eval()

        # saving model output and ground truth
        preds = []
        trues = []
        q_preds = []  # quantile forecasts (B, H, C, Q), when the model has a quantile head
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *extra) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)
                
                            
                outputs = self._forward_batch(self.model, batch_x, batch_y, batch_x_mark, batch_y_mark, *extra)
                if isinstance(outputs, tuple):
                    outputs, q_out = outputs
                    q_out = self._inverse_quantiles(q_out.detach().cpu().numpy())
                    q_preds.append(q_out)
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

        q_arr = None
        if q_preds:
            q_arr = np.concatenate(q_preds, axis=0).astype(np.float32)
            q_arr = q_arr.reshape(-1, *q_arr.shape[-3:])

        return_type = return_type.lower()
        if return_type == "array":
            return (preds.astype(np.float32), q_arr) if q_arr is not None else preds.astype(np.float32)
        
        elif return_type == "dataframe":

            # prepare prediction df based on previously generated future_df

            future_df_pred = self.future_df_all.copy()
            future_df_pred['data'] = preds.flatten()
            future_long = future_df_pred
            future_df_pred = long_to_wide(future_df_pred)
            if q_arr is not None:
                future_df_pred = self._with_quantile_columns(future_df_pred, future_long, q_arr)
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

        # delete large test data from memory to save space (already loaded in DataLoader)
        del self.X_test, self.y_test, self.X_mark_test, self.y_mark_test

        # set model to evaluation mode
        self.model.eval()

        # saving model output and ground truth
        preds = []
        trues = []
        q_preds = []  # quantile forecasts (B, H, C, Q), when the model has a quantile head
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, *extra) in enumerate(test_loader):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                batch_x_mark, batch_y_mark = batch_x_mark.to(self.device), batch_y_mark.to(self.device) # add time features
                batch_x = self._preprocess_batch(batch_x)
                


                # if i == 0:
                #     print(f"test 0: ")
                #     print(f"batch_x: {batch_x.shape} | {batch_x[0,:2,:]}")
                #     print(f"batch_x_mark: {batch_x_mark.shape} | {batch_x_mark[0,:2,:]}")

                #     print(f"batch_y: {batch_y.shape} | {batch_y[0,-2:,:]}")
                #     print(f"batch_y_mark: {batch_y_mark.shape} | {batch_y_mark[0,-2:,:]}")
                            
                outputs = self._forward_batch(self.model, batch_x, batch_y, batch_x_mark, batch_y_mark, *extra)
                if isinstance(outputs, tuple):
                    outputs, q_out = outputs
                    q_out = self._inverse_quantiles(q_out.detach().cpu().numpy())
                    q_preds.append(q_out)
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
        

        if q_preds:
            q_arr = np.concatenate(q_preds, axis=0).astype(np.float32)
            self.last_quantile_preds_ = q_arr.reshape(-1, *q_arr.shape[-3:])

        if return_type == "array":
            if q_preds:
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
            

    def _adjust_learning_rate(self, optimizer, epoch, learning_rate, lradj_type='type1'):

        # lr = args.learning_rate * (0.2 ** (epoch // 2))
        if lradj_type == 'type1':
            lr_adjust = {epoch: learning_rate * (0.5 ** ((epoch - 1) // 1))}
        elif lradj_type == 'type2':
            lr_adjust = {
                2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
                10: 5e-7, 15: 1e-7, 20: 5e-8
            }
        elif lradj_type == 'type3':
            lr_adjust = {epoch: learning_rate}
        if epoch in lr_adjust.keys():
            lr = lr_adjust[epoch]
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr * param_group.get('lr_scale', 1.0)
            logger.debug('Updating learning rate to {}'.format(lr))

