import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("tsmixer", "ts_mixer")
class TSMixerForecaster(DeepLearningForecaster):
    """
    TSMixer — Lightweight MLP-Mixer architecture for multivariate time series forecasting.

    Overview:
        TSMixer is a simple yet powerful neural architecture designed for efficient
        multivariate time series forecasting. Instead of attention mechanisms or
        recurrent operations, TSMixer adopts MLP-Mixer–style blocks that separately
        mix information across the **temporal dimension** and **channel dimension**.

        This decoupled mixing strategy enables:
        - efficient long-range temporal dependency modeling,
        - effective inter-channel interaction learning,
        - significantly reduced computation and memory usage compared to transformers.

        TSMixer achieves strong forecasting accuracy across benchmarks while being
        lightweight and easy to train, making it suitable for large-scale or
        resource-constrained forecasting applications.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the historical input window.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Decoder conditioning length (unused in TSMixer).
    device : str, optional
        Device name such as "cuda" or "cpu". If None, automatically selects GPU if available.

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - e_layers : int  
        - d_layers : int  
        - factor : int  
        - enc_in : int  
        - dec_in : int  
        - c_out : int  
        - features : str  
        - dropout : float  
        - d_model : int  
        - embed : str  
        - freq : str  
        - n_heads : int  
        - d_ff : int  
        - activation : str  

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset-specific metadata such as frequency information.

    inverse : bool, default=False
        Whether to invert normalization on outputs.
    sampling : str, default='none'
        Strategy for training window sampling.
    sampling_rate : float, default=1.0
        Fraction of windows used when sampling.
    verbose : bool, default=True
        Whether to print training progress logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Chen, Y., Wu, H., Zeng, A., Liu, Y., Zhang, H., Wang, J., & Long, M. (2023).
           *TSMixer: Lightweight MLP-Mixer Model for Multivariate Time Series Forecasting.*  
           Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining.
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
            "model": "tsmixer",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "e_layers": 2,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7, 
            "features": "M",
            "dropout": 0.1,
            "d_model": 512,
            "embed":"timeF",
            "freq":"h",
            "factor":3,
            "n_heads":8,
            "d_ff":2048,
            "activation":"gelu"
        }, model_config)

        self.dataset_config = dataset_config
        self.model_config["freq"] = dataset_config.get("frequency", "t")
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TSMixer import Model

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
            dropout=self.model_config["dropout"],
            embed=self.model_config["embed"],
            freq=self.model_config["freq"],
            factor=self.model_config["factor"],
            n_heads=self.model_config["n_heads"],
            d_ff=self.model_config["d_ff"],
            activation=self.model_config["activation"]
        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 'h')

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    