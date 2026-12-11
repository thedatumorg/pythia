import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("patchtst", "patch_tst")
class PatchTSTForecaster(DeepLearningForecaster):
    """
    PatchTST — Patch-based Transformer for long-term time series forecasting.

    Overview:
        PatchTST reformulates time series forecasting as a patch-level representation 
        learning problem. Instead of feeding every timestamp token into a Transformer, 
        PatchTST segments the input sequence into non-overlapping patches and applies 
        channel-independent self-attention to model long-range temporal dependencies.  

        This patching strategy reduces sequence length, improves computational 
        efficiency, and enables the model to focus on mid- and long-range structure.  
        PatchTST has demonstrated strong state-of-the-art performance across many 
        long-horizon forecasting benchmarks.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each multivariate time series.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; PatchTST does not require decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the PatchTST model. Supported keys include:
        - model : str  
            Model identifier, e.g., "patch_tst".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - e_layers : int  
            Number of Transformer encoder layers.
        - d_layers : int  
            Decoder layers (kept for API compatibility).
        - factor : int  
            ProbSparse attention factor.
        - n_heads : int  
            Number of attention heads.
        - d_model : int  
            Patch embedding dimension.
        - d_ff : int  
            Feed-forward network dimension.
        - dropout : float  
        - activation : str  
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - top_k : int  
            Number of frequency components kept in spectral selection.
        - num_kernels : int  
            Kernel size options for convolutional patch embedding.
        - patch_len : int  
            Length of each patch segment.
        - batch_size : int  

        See ``pythia.forecasting.default_model_config(name)``  
        for an example configuration.

    dataset_config : dict, optional  
        Dataset parameters such as dataset name and temporal frequency.

    inverse : bool, default=False
        Whether to apply inverse normalization after forecasting.
    sampling : str, default='none'
        Sampling strategy applied during dataset construction.
    sampling_rate : float, default=1.0
        Proportion of data samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to show training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).
           "A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers."
           International Conference on Learning Representations (ICLR).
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
            "model": "patchtst",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,                     
            "e_layers": 1, 
            "d_layers": 1,   
            "factor": 3, 
            "n_heads": 2,
            "d_model": 512,
            "d_ff": 2048,
            "dropout": 0.1,
            "activation": "gelu",
            "embed": "timeF",
            "top_k": 5,
            "num_kernels": 6,
            "patch_len": 16,
            "batch_size": 32
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.PatchTST import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            patch_len=self.model_config["patch_len"],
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
        )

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
    