import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("rmlp")
class RMLPForecaster(DeepLearningForecaster):
    """
    RMLP — Residual Multilayer Perceptron model for lightweight time series forecasting.

    Overview:
        RMLP is a simplified feed-forward architecture that introduces residual 
        connections into multilayer perceptrons to enhance gradient flow and stabilize 
        training. By applying channel-independent residual MLP blocks, the model learns 
        temporal dependencies efficiently without relying on convolution or attention 
        mechanisms.  

        This design was introduced as a core building block in the CycleNet framework, 
        demonstrating strong performance as a lightweight and fast forecasting model, 
        particularly for periodic and structured time series data.

    Parameters
    ----------
    num_features : int
        Number of input channels in the time series.
    seq_len : int, default=96
        Length of the input context window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; RMLP does not require decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the RMLP model. Supported keys include:
        - model : str  
            Model identifier, e.g., "rmlp".
        - task_name : str  
        - d_model : int  
            Hidden dimension of MLP layers.
        - learning_rate : float  
        - batch_size : int  
        - num_epochs : int  

        See ``pythia.forecasting.default_model_config(name)``  
        for example configurations.

    dataset_config : dict, optional  
        Dataset parameters such as dataset name and frequency.

    inverse : bool, default=False
        Whether to apply inverse normalization after prediction.
    sampling : str, default='none'
        Sampling strategy applied when constructing training samples.
    sampling_rate : float, default=1.0
        Fraction of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to display training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Lin, S., Lin, W., Hu, X., Wu, W., Mo, R., & Zhong, H. (2024).
           "CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns."
           Thirty-eighth Conference on Neural Information Processing Systems (NeurIPS).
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
            "model": "rmlp",
            "task_name": "long_term_forecast",
            "d_model": 128,
            "learning_rate": 0.001,
            "batch_size": 16,
            "num_epochs": 50
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.RMLP import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            num_features=self.num_features,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            label_len=self.label_len,
            d_model=self.model_config.get('d_model', 128),
            learning_rate=self.model_config.get('learning_rate', 0.001),
            batch_size=self.model_config.get('batch_size', 16),
            num_epochs=self.model_config.get('num_epochs', 50),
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
    