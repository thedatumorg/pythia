import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("frets")
class FreTSForecaster(DeepLearningForecaster):
    """
    FreTS — Frequency-domain MLP model for efficient time series forecasting.

    Overview:
        FreTS is based on the principle that multivariate time series often exhibit 
        strong regularity in the frequency domain. Instead of relying on attention 
        or complex sequence models, FreTS applies lightweight MLPs over Fourier-
        transformed representations to efficiently capture periodic structure and 
        long-range dependencies. By operating directly in the spectral domain and 
        leveraging channel-independent modeling, FreTS achieves excellent accuracy 
        with significantly reduced computational cost.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; FreTS does not require decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the FreTS model. Supported keys include:
        - model : str  
            Model identifier, e.g., "frets".
        - task_name : str  
            Forecasting task type.
        - label_length : int  
            Portion of the sequence used for frequency conditioning.
        - batch_size : int  
        - num_epochs : int  
        - learning_rate : float  
        - enc_in : int  
            Encoder input dimension.
        - c_out : int  
            Output dimension.
        - channel_independence : str  
            Whether channels are modeled independently ("1") or jointly ("0").

        See ``pythia.forecasting.default_model_config(name)``  
        for an example configuration.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
        - frequency : str  
    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to use when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Yi, K., Zhang, Q., Fan, W., Wang, S., Wang, P., He, H., & Niu, Z. (2023).
           "Frequency-domain MLPs are More Effective Learners in Time Series Forecasting."
           Advances in Neural Information Processing Systems (NeurIPS), 36, 76656–76679.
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
            "model": "frets",
            "task_name": "long_term_forecast",
            "label_length": 12,
            "batch_size": 64,
            "num_epochs": 10,
            "learning_rate": 0.001,
            "enc_in": 1,
            "c_out": 1,
            "channel_independence": "1",
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.FreTS import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            channel_independence=self.model_config['channel_independence'],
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
    