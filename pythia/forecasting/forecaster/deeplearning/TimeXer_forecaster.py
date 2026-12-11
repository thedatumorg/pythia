import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("timexer")
class TimeXerForecaster(DeepLearningForecaster):
    """
    TimeXer — Patch-based transformer-style architecture for efficient long-term
    time series forecasting.

    Overview:
        TimeXer applies patch segmentation, lightweight attention, and temporal 
        decomposition to efficiently model long-range dependencies in time series.
        By converting the input sequence into patches, TimeXer reduces sequence 
        length and computational cost while preserving multiscale temporal patterns.
        The architecture supports multi-channel forecasting and incorporates moving
        average decomposition to separate trend and residual components.

        TimeXer is designed as a compact alternative to full transformer models 
        while retaining strong forecasting performance on multivariate datasets.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the historical input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Decoder conditioning length (unused in TimeXer).
    device : str, optional
        Device identifier such as "cuda" or "cpu". If None, automatically selects
        "cuda" when available.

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
        - d_model : int  
        - d_ff : int  
        - batch_size : int  
        - n_heads : int  
        - moving_avg : int  
        - dropout : float  
        - embed : str  
        - activation : str  
        - top_k : int  
        - freq : str  
        - distil : bool  
        - features : str  
        - use_norm : int  
        - patch_len : int  

        See ``pythia.forecasting.default_model_config(name)`` for full examples.

    dataset_config : dict, optional
        Dataset-level metadata such as input frequency or normalization details.

    inverse : bool, default=False
        Whether to apply inverse normalization to outputs.
    sampling : str, default='none'
        Strategy for sampling training windows.
    sampling_rate : float, default=1.0
        Fraction of windows used when sampling is enabled.
    verbose : bool, default=True
        Whether to log training progress.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Wang, Y., Wu, H., Dong, J., Liu, Y., Qiu, Y., Zhang, H., 
           Wang, J., & Long, M. (2024).
           *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables.*  
           Advances in Neural Information Processing Systems (NeurIPS).
    """

    _tags = {"python_dependencies": ["einops", "reformer-pytorch"]}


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
            "model": "reformer",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "e_layers": 1,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7,
            "d_model": 256,
            "d_ff": 2048,
            "batch_size": 4,
            "n_heads": 8,
            "moving_avg": 25,
            "dropout": 0.1,
            "embed": "timeF",
            "activation": "gelu",
            "top_k": 5,
            "freq": "h",
            "distil": True,
            "features": "M",
            "use_norm": 1,
            "patch_len": 16,
        }, model_config)

        self.dataset_config = dataset_config

        if self.seq_len < 16:
            self.model_config["patch_len"] = 1
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TimeXer import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            n_heads=self.model_config["n_heads"],
            moving_avg=self.model_config["moving_avg"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            embed=self.model_config["embed"],
            activation=self.model_config["activation"],
            top_k=self.model_config["top_k"],
            freq=self.model_config["freq"],
            distil=self.model_config["distil"],
            features=self.model_config["features"],
            use_norm=self.model_config["use_norm"],
            patch_len=self.model_config["patch_len"],
            device=self.device,
        )

        # Adjust patch_len if seq len/time series is too short
        if self.seq_len < 16 or self.seq_len < configs.patch_len:
            configs.patch_len = 1
        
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
    