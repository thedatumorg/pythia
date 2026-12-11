import torch
from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("micn")
class MICNForecaster(DeepLearningForecaster):
    """
    MICN — Multi-scale Interpretable Convolutional Network for forecasting.

    MICN models both local and global temporal dependencies using a multi-scale 
    convolutional architecture to capture fine-grained patterns and long-range trends.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; MICN does not explicitly require 
        decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster 
        selects "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the MICN model. Supported keys include:

        - ``model`` (str): Model identifier, e.g., "micn".
        - ``task_name`` (str): The specific forecasting task.
        - ``num_epochs`` (int): Training iterations.
        - ``learning_rate`` (float): Optimizer learning rate.
        - ``d_model`` (int): Hidden dimension of the model.
        - ``e_layers`` (int): Number of encoder layers.
        - ``d_layers`` (int): Number of decoder layers.
        - ``embed`` (str): Embedding strategy (e.g., "timeF").
        - ``batch_size`` (int): Training batch size.

        See ``pythia.forecasting.default_model_config(name)`` 
        for an example configuration.
    dataset_config : dict, optional
        Dataset configuration containing keys such as:

        - ``dataset`` (str): Name of the dataset.
        - ``frequency`` (str): Temporal frequency (e.g., "h").

    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Wang, H., Peng, J., Huang, F., Wang, J., Chen, J., & Xiao, Y. (2023).
           "MICN: Multi-scale Local and Global Context Modeling for Long-term 
           Series Forecasting." The Eleventh International Conference on 
           Learning Representations (ICLR).
    """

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

        # Device setup
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))

        # Default model configuration
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "micn",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "d_model": 512,
            "seq_len": 96,
            "label_len": 96,
            "pred_len": 96,
            "e_layers": 2,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7,
            "des": "Exp",
            "n_heads":8,
            "embed":"timeF",
            "dropout": 0.1,
            "batch_size": 32,
            "freq": "h"
        }, model_config)

        self.model_config['freq'] = dataset_config['frequency']
        
        self.dataset_config = dataset_config or {}
        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the MICN model."""

        from ...models.MICN import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            d_model=self.model_config["d_model"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            n_heads=self.model_config["n_heads"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            embed=self.model_config["embed"],
            freq=self.model_config["freq"],
            device=self.device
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
    