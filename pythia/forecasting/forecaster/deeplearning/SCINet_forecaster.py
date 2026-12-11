import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("scinet", "sci_net")
class SCINetForecaster(DeepLearningForecaster):
    """
    SCINet — Sample Convolution + Interaction Network for long-term 
    time series forecasting.

    Overview:
        SCINet introduces a hierarchical *sample convolution* structure designed to 
        progressively downsample and upsample time series while modeling interactions 
        across temporal scales. The network decomposes a sequence into multiple 
        branches, applying convolution-based feature extraction and cross-scale 
        interaction modules that enhance the ability to capture complex patterns.  

        SCINet is particularly effective for long-horizon forecasting tasks, where 
        multi-scale temporal information and structured interactions improve 
        prediction accuracy over traditional CNN or Transformer approaches.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in the time series.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for API compatibility; SCINet does not require decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the SCINet model. Supported keys include:
        - model : str  
            Model identifier, e.g., "sci_net".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Downsampling factor.
        - enc_in : int  
        - dec_in : int  
        - c_out : int  
            Output dimension.
        - d_model : int  
            Hidden dimension.
        - d_ff : int  
            Feed-forward network dimension.
        - des : str  
            Description flag (e.g., "Exp").
        - batch_size : int  
        - n_heads : int  
            Head count for interaction or hybrid attention modules.
        - dropout : float  
        - freq : str  
            Temporal frequency indicator (e.g., "h").

        See ``pythia.forecasting.default_model_config(name)``  
        for example configurations.

    dataset_config : dict, optional
        Dataset parameters such as dataset name and frequency.

    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used to construct training samples.
    sampling_rate : float, default=1.0
        Fraction of samples used during sampling.
    verbose : bool, default=True
        Whether to display training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Liu, M., Zeng, A., Chen, M., Xu, Z., Lai, Q., Ma, L., & Xu, Q. (2022).
           "SCINet: Time Series Modeling and Forecasting with Sample Convolution and Interaction."
           Thirty-sixth Conference on Neural Information Processing Systems (NeurIPS).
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
            "model": "scinet",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "e_layers": 2,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7,
            "d_model": 512,
            "d_ff": 2048,
            "des": 'Exp', 
            "batch_size": 32,
            "n_heads": 8,
            "dropout": 0.1,
            "freq": "h",
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.Crossformer import Model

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
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            device=self.device,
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
    