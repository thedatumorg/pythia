import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("timemixer")
class TimeMixerForecaster(DeepLearningForecaster):
    """
    TimeMixer — Decomposable Multiscale Mixing for long-term time series forecasting.

    Overview:
        TimeMixer is a decomposable multiscale architecture designed to efficiently 
        model long-term temporal dependencies. The model performs series decomposition, 
        multiscale down-sampling, and channel-independent mixing to capture both 
        coarse- and fine-grained temporal dynamics.

        TimeMixer introduces a multiscale mixing mechanism that processes the input 
        sequence at progressively reduced resolutions, enabling efficient modeling of 
        long contexts while preserving important temporal structures. Its modular design 
        supports decomposition-based forecasting, feature normalization, and flexible 
        down-sampling strategies.

        The model has demonstrated strong performance across diverse long-term forecasting 
        benchmarks while maintaining low computational overhead.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the historical input window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Conditioning length for decoder modules (unused in TimeMixer).
    patch_len : int, default=16
        Optional segmentation length for local processing.
    device : str, optional
        Device identifier such as "cuda" or "cpu". If None, automatically selects "cuda" 
        when available.

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - d_ff : int  
        - e_layers : int  
        - d_layers : int  
        - factor : int  
        - n_heads : int  
        - d_model : int  
        - dropout : float  
        - activation : str  
        - embed : str  
        - down_sampling_layers : int  
        - down_sampling_window : int  
        - down_sampling_method : str  
        - batch_size : int  
        - channel_independence : int  
        - decomp_method : str  
        - moving_avg : int  
        - patience : int  
        - top_k : int  
        - num_kernels : int  
        - use_norm : int  

        See ``pythia.forecasting.default_model_config(name)`` for example configurations.

    dataset_config : dict, optional
        Dataset-level metadata such as frequency or normalization settings.

    inverse : bool, default=False
        Whether to apply inverse scaling to model outputs.
    sampling : str, default='none'
        Sampling strategy for sequence selection.
    sampling_rate : float, default=1.0
        Fraction of sampled windows when sampling is enabled.
    verbose : bool, default=True
        If True, prints training progress.
    random_state : int, default=42
        Seed for reproducibility.

    References
    ----------
    .. [1] Wang, S., Wu, H., Shi, X., Hu, T., Luo, H., Ma, L., Zhang, J. Y., & Zhou, J. (2024).
           "TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting."
           International Conference on Learning Representations (ICLR).
    """

    def __init__(self, 
                 num_features,
                 seq_len=96,
                 pred_len=96, 
                 label_len=0,
                 patch_len=16,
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
        self.patch_len = patch_len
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
            "model": "TimeMixer",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.01,                    
            "d_ff": 32, 
            "e_layers": 2, 
            "d_layers": 1,   
            "factor": 1, 
            "n_heads": 8,
            "d_model": 16,
            "dropout": 0.1,
            "activation": "gelu",
            "embed": "timeF",
            "down_sampling_layers": 3, # need to change when the ts length is small
            "down_sampling_window": 2,
            "batch_size": 128,
            "down_sampling_method": "avg",
            "top_k": 5,
            "num_kernels": 6,
            "channel_independence": 1,
            "decomp_method": "moving_avg",
            "moving_avg": 25,
            "patience": 10,
            "use_norm": 1

        }, model_config)

        if self.seq_len <= 10:
            self.model_config["down_sampling_layers"] = 1
            
        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TimeMixer import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            patch_len=self.patch_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            factor=self.model_config["factor"],
            n_heads=self.model_config["n_heads"],
            dropout=self.model_config["dropout"],
            embed=self.model_config["embed"],
            freq=self.dataset_config["frequency"],
            top_k=self.model_config["top_k"],
            num_kernels=self.model_config["num_kernels"],
            activation=self.model_config["activation"],
            down_sampling_layers=self.model_config["down_sampling_layers"],
            down_sampling_window=self.model_config["down_sampling_window"],
            channel_independence=self.model_config["channel_independence"],
            decomp_method=self.model_config["decomp_method"],
            moving_avg=self.model_config["moving_avg"],
            use_norm=self.model_config["use_norm"],
            down_sampling_method=self.model_config["down_sampling_method"]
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
    