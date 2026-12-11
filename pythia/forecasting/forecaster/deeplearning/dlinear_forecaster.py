import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("dlinear")
class DLinearForecaster(DeepLearningForecaster):
    """
    DLinear — Decomposition-based linear forecaster for long-term time series prediction.

    Overview:
    DLinear decomposes an input series into trend and remainder (seasonal/residual) components 
    via a moving-average smoothing. It then models each component with a separate linear layer, 
    and sums their outputs to produce predictions. This design yields a highly efficient and 
    interpretable model that often outperforms more complex architectures on long-horizon forecasting tasks.  

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; not used by DLinear.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the DLinear model. Supported keys include:
        - model : str  
            Model identifier, e.g., "dlinear".
        - task_name : str  
            Forecasting task type, e.g., "long_term_forecast".
        - num_epochs : int  
            Number of training epochs.
        - learning_rate : float  
            Learning rate for optimization.
        - d_ff : int  
            Hidden size of the linear projection (if used).
        - e_layers : int  
            Number of decomposition layers (if implemented as multi-layer decomposition).
        - d_layers : int  
            Number of linear layers applied (if multiple layers are used).
        - factor : int  
            Factor controlling moving-average window or decomposition strength.
        - batch_size : int  
            Training batch size.
        - moving_avg : int  
            Window size for moving-average decomposition (trend extraction).

        See ``pythia.forecasting.default_model_config(name)`` for an example configuration.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").
    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Zeng, A., Chen, M., Zhang, L., Xu, Q., & Li, P. (2023). 
           "Are Transformers Effective for Time Series Forecasting?" 
           Proceedings of the AAAI Conference on Artificial Intelligence (AAAI).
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

        from ...models.DLinear import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            factor=self.model_config["factor"],
            moving_avg=self.model_config["moving_avg"]
        )
        
        model = Model(configs, individual=self.model_config.get("individual", False)).to(self.device)
        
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
    