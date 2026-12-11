import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("tcn")
class TCNForecaster(DeepLearningForecaster):
    """
    TCN — Temporal Convolutional Network for time series forecasting.

    Overview:
        A Temporal Convolutional Network (TCN) uses dilated causal convolutions to 
        capture long-range temporal dependencies without recurrence. By stacking 
        dilated convolutional layers with increasing receptive fields and residual 
        connections, TCNs provide stable, efficient sequence modeling and often 
        outperform recurrent networks on long-context forecasting tasks.

    Parameters
    ----------
    num_features : int
        Number of input channels in the time series.
    seq_len : int, default=96
        Length of the input sequence window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for API consistency; TCN does not use decoder labels.
    device : str, optional
        Device identifier such as "cuda" or "cpu". If None, defaults to "cuda" when 
        available, otherwise "cpu".

    model_config : dict, optional
        Configuration parameters for the TCN model. Supported keys include:
        - model : str  
            Model identifier, e.g., "tcn".
        - kernel_size : int  
            Convolution kernel size.
        - num_epochs : int  
        - learning_rate : float  
        - dropout : float  
        - batch_size : int  
        - num_filters : int  
            Number of convolutional filters.
        - num_layers : int  
            Number of stacked TCN layers.

        See ``pythia.forecasting.default_model_config(name)``  
        for an example configuration.

    dataset_config : dict, optional  
        Dataset information such as dataset name and temporal frequency.

    inverse : bool, default=False
        Whether to apply inverse transformation to predictions.
    sampling : str, default='none'
        Sampling strategy used to construct training windows.
    sampling_rate : float, default=1.0
        Fraction of samples retained during sampling.
    verbose : bool, default=True
        Whether to display logs during training and evaluation.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Bai, S., Kolter, J. Z., & Koltun, V. (2018).
           "An Empirical Evaluation of Generic Convolutional and Recurrent Networks 
           for Sequence Modeling." arXiv:1803.01271.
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
            "model": "tcn",
            "kernel_size": 3,
            "num_epochs": 10,
            "learning_rate": 0.001,
            "dropout": 0.2,
            "batch_size": 128,
            "num_filters": 3,
            "num_layers": 2
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.Tcn import TCNNetwork

        configs = SimpleNamespace(
            input_size=self.num_features,
            output_size=self.num_features,
            horizon_size=self.pred_len,
            num_filters=self.model_config.get("num_filters", 32),
            num_layers=self.model_config.get("num_layers", 2),
            kernel_size=self.model_config.get("kernel_size", 2),
            dropout=self.model_config.get("dropout", 0.1),
            
        )

        model = TCNNetwork(**vars(configs)).to(self.device)

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    