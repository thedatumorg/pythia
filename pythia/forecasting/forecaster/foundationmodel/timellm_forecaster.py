import torch
import numpy as np

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset
from .deeplearning_base import FoundationModelForecaster

from ..base import register
from ...utils.frame import wide_to_long, detect_format
import logging

logger = logging.getLogger(__name__)

@register("timellm", "time_llm")
class TimesLLMForecaster(FoundationModelForecaster):
    """
    Time-LLM — reprograms a frozen large language model for time-series forecasting.

    Overview:
        Patches of the input series are reprogrammed into the LLM embedding space via text prototypes and
        combined with a domain prompt (``prompt_domain``); a frozen LLM backbone (``llm_model``,
        ``llm_layers``) processes them and a projection head outputs the forecast. Registered as ``timellm``.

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
        - patch_len
        - stride
        - learning_rate [0.001]
        - num_epochs [1]
        - batch_size [16]
        - patience [3]
        - task_name
        - d_ff
        - llm_dim
        - llm_model
        - llm_layers
        - prompt_domain
        - dropout
        - d_model
        - n_heads
        - max_length [2048]
        - num_tokens [1000]
        - few_shot_rate [1.0]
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

    _tags = {"python_dependencies": ["transformers"]}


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
        
        """
        Initialize the forecaster with dataset, model, and training parameters.
        
        Parameters:
        -----------
        num_features: int
            num of dataset features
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
        
        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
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
            "model": "TimeLLM",
            "task_name": "long_term_forecast",
            "num_epochs": 100,
            "learning_rate": 0.01,                    
            "d_ff": 128, 
            "d_model": 32,
            "llm_layers": 32,
            "batch_size": 24,
            "patch_len": 16,
            "stride": 8,
            "llm_dim": 768,
            "llm_model": "GPT2",
            "prompt_domain": 0,
            "dropout": 0.1,
            "n_heads": 8
        }, model_config)

        if self.seq_len <= 32:
            self.model_config["patch_len"] = 1
            self.model_config["stride"] = 1

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _update_batch_size_train(self):
        """Check batch size and adjust if necessary to avoid OOM on large-scale multivariate data."""
        # check batch size to avoid OOM on large-scale multivarite data
        self.batch_size_new = self.batch_size
        if self.num_features >= 50:
            self.batch_size_new = min(self.batch_size, 1)
        elif self.num_features >= 25:
            self.batch_size_new = min(self.batch_size, 2)

        # check the combined effect of num_features and pred_len on input size, and adjust batch size accordingly
        if self.num_features * self.pred_len >= 5000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 1)
        elif self.num_features * self.pred_len >= 1000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 2)
        elif self.num_features * self.pred_len >= 500:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 4)
        
        if self.batch_size_new != self.batch_size:
            logger.warning(f"Warning: Adjusting batch size from {self.batch_size} to {self.batch_size_new} to avoid OOM.")
            self.batch_size = self.batch_size_new

        if self.batch_size <= 2:
            logger.warning("Warning: Large Dataset Detected. Change the model config to reduce model size or increase batch size if you have sufficient GPU memory to avoid OOM.")
            self._initialize_model_efficient_training()

    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 1)
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        from ...models.TimeLLM import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.pred_len, #self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_ff=self.model_config["d_ff"],
            llm_dim=self.model_config["llm_dim"],
            patch_len=self.model_config["patch_len"],
            stride=self.model_config["stride"],
            llm_model=self.model_config["llm_model"],
            llm_layers=self.model_config["llm_layers"],
            prompt_domain=self.model_config["prompt_domain"],
            dropout=self.model_config["dropout"],
            d_model=self.model_config["d_model"],
            n_heads=self.model_config["n_heads"],
            max_length=self.model_config.get("max_length", 2048),
            num_tokens=self.model_config.get("num_tokens", 1000)
        )
        

        logger.debug(configs)

        model = Model(configs).to(self.device)
        

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    
    def _initialize_model_efficient_training(self):
        """Create and initialize the model instance with efficient training settings."""

        self.model_config = {
            "model": "timellm",
            "aliases": ["time_llm"],
            "task_name": "long_term_forecast",
            "num_epochs": 3,
            "learning_rate": 0.01,                    
            "d_ff": 64, 
            "d_model": 8,
            "llm_layers": 2,
            "batch_size": 1,
            "patch_len": 16,
            "stride": 8,
            "llm_dim": 768,
            "llm_model": "BERT",
            "prompt_domain": 0,
            "dropout": 0.1,
            "n_heads": 8,
            "max_length": 256,
            "num_tokens": 256
        }
        logger.debug('%s %s', "Initialized model config for efficient training:", self.model_config)

        self.model = self._initialize_model()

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
        self._update_batch_size_train()
        
        train_loader = DataLoader(train_dataset, 
                                  batch_size=self.batch_size, 
                                  shuffle=True,
                                  drop_last=False)
        val_loader = DataLoader(val_dataset, 
                                batch_size=self.batch_size, 
                                shuffle=False,
                                drop_last=False)
        

        return train_loader, val_loader
    
    