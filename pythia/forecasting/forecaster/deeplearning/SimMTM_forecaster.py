import torch
import numpy as np

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset
from .deeplearning_base import DeepLearningForecaster

from ..base import register

from ...utils.frame import wide_to_long, detect_format
import logging

logger = logging.getLogger(__name__)

@register("simmtm", "sim_mtm")
class SimMTMForecaster(DeepLearningForecaster):
    """
    SimMTM — Simple pre-training framework for masked time-series modeling.

    SimMTM is adapted here for fine-tuning on downstream forecasting tasks.
    The model learns robust temporal representations by reconstructing masked 
    segments of the input sequence, enabling strong generalization.

    Parameters
    ----------
    num_features : int
        Number of input channels in the time series.
    seq_len : int, default=96
        Length of the input sequence used during fine-tuning.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; forecasting mode does not explicitly require 
        decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, selects "cuda" when 
        available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the SimMTM forecasting model. Supported 
        keys include:

        - ``model`` (str): Model identifier, e.g., "sim_mtm".
        - ``task_name`` (str): Typically "finetune" for downstream forecasting.
        - ``e_layers`` (int): Number of encoder layers.
        - ``d_layers`` (int): Number of decoder layers.
        - ``d_model`` (int): Hidden dimension of Transformer layers.
        - ``n_heads`` (int): Number of attention heads.
        - ``d_ff`` (int): Dimension of feed-forward sublayers.
        - ``dropout`` (float): Dropout rate.
        - ``embed`` (str): Embedding strategy (e.g., "timeF").
        - ``batch_size`` (int): Training batch size.

        See ``pythia.forecasting.default_model_config(name)`` 
        for an example configuration.
    dataset_config : dict, optional  
        Dataset metadata such as dataset name and frequency.
    inverse : bool, default=False
        Whether to apply inverse normalization after forecasting.
    sampling : str, default='none'
        Sampling strategy for constructing training windows.
    sampling_rate : float, default=1.0
        Fraction of samples to use during sampling.
    verbose : bool, default=True
        Whether to print logs during training and evaluation.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Dong, J., Wu, H., Zhang, H., Zhang, L., Wang, J., & Long, M. (2023).
           "SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling."
           Advances in Neural Information Processing Systems (NeurIPS).
    """

    _tags = {"python_dependencies": ["einops", "reformer-pytorch", "seaborn"]}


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
            "model": "sim_mtm",
            "task_name": "long_term_forecast",
            "e_layers": 2,
            "d_layers": 2,
            "num_epochs": 10,
            "d_model": 128,
            "n_heads": 8,
            "d_ff": 256,
            "dropout": 0.1,
            "num_layers": 4,
            "factor": 5,
            "activation": "gelu",
            "embed": "timeF",
            "head_dropout": 0.1,
            "batch_size": 16,
            "freq": "h",
            "top_k": 5,
        }, model_config)

        self.dataset_config = dataset_config
        self.model_config['freq'] = dataset_config['frequency']

        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.SimMTM import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            e_layers=self.model_config['e_layers'],
            d_layers=self.model_config['d_layers'],
            d_model=self.model_config['d_model'],
            n_heads=self.model_config['n_heads'],
            d_ff=self.model_config['d_ff'],
            dropout=self.model_config['dropout'],
            num_layers=self.model_config['num_layers'],
            factor=self.model_config['factor'],
            activation=self.model_config['activation'],
            embed=self.model_config['embed'],
            head_dropout=self.model_config['head_dropout'],
            freq=self.model_config['freq'],
            top_k=self.model_config['top_k'],      
            output_attention=self.model_config.get('output_attention', False),      
            device=self.device,
        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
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
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 2)
        elif self.num_features * self.pred_len >= 20000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 4)
        elif self.num_features * self.pred_len >= 5000:
            self.batch_size_new = min(self.batch_size, self.batch_size_new, 8)
        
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