import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("tft", "temporal_fusion_transformer")
class TFTForecaster(DeepLearningForecaster):
    """
    TFT — Temporal Fusion Transformer for interpretable multi-horizon 
    time series forecasting.

    Overview:
        The Temporal Fusion Transformer (TFT) combines recurrent layers, 
        variable selection networks, multi-head attention, and gating mechanisms 
        to model complex temporal patterns while maintaining interpretability.  
        TFT integrates static metadata, known future inputs, and historical time 
        series to produce multi-horizon forecasts with built-in explanations via 
        attention weights and variable importance scores.

        Its fusion of local processing (via LSTMs) and global context modeling 
        (via attention) enables strong performance on long-term and 
        multi-resolution forecasting tasks.

    Parameters
    ----------
    num_features : int
        Number of input features (channels).
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Conditioning length for decoder input.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, defaults to "cuda" when
        available; otherwise "cpu".

    model_config : dict, optional
        Configuration dictionary for TFT. Supported keys include:
        - model : str  
            Model identifier, e.g., "tft".
        - aliases : list of str  
            Alternative names, such as "temporal_fusion_transformer".
        - task_name : str  
        - num_epochs : int  
        - batch_size : int  
        - learning_rate : float  
        - enc_in : int  
            Encoder input dimension.
        - moving_avg : int  
        - dropout : float  
        - label_len : int  
            Decoder label length.
        - embed : str  
            Time feature embedding strategy.
        - d_model : int  
            Hidden dimension for transformer components.
        - c_out : int  
            Output dimension.
        - n_heads : int  
            Number of attention heads.
        - freq : str  
            Time series frequency (e.g., "h").

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Information about dataset and sampling frequency.

    inverse : bool, default=False
        Whether to apply inverse scaling to predictions.
    sampling : str, default='none'
        Strategy for sampling windows during training.
    sampling_rate : float, default=1.0
        Proportion of samples retained during sampling.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021).
           "Temporal Fusion Transformers for Interpretable Multi-Horizon Time Series Forecasting."
           International Journal of Forecasting, 37(4), 1748–1764.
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
            "model": "tft",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "batch_size": 32,
            "learning_rate": 0.001,
            "enc_in": 1,
            "moving_avg": 3,
            "dropout": 0.1,
            "label_len": 10,
            "embed": "timeF",
            "d_model": 64,
            "c_out": 1,
            "n_heads": 8,
            "freq": "h"
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TFT import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,     # Input sequence length
            pred_len=self.pred_len,   # Forecast horizon
            enc_in=self.num_features, # Number of input features (multivariate)
            moving_avg=self.model_config.get("moving_avg"),        # Moving average period for smoothing
            label_len=self.model_config.get("label_len"),        # Length of historical data used for prediction
            data='data',
            embed=self.model_config.get("embed"),       # Type of time feature embedding
            d_model=self.model_config.get("d_model"),        # Dimensionality of the model
            n_heads=self.model_config.get("n_heads"),           # Number of attention heads in the transformer
            c_out=self.num_features,  # Number of output channels (same as input features)
            freq=self.dataset_config['frequency'],  # Frequency of the time series data
            dropout=self.model_config.get("dropout", 0.1),  # Dropout rate for regularization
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
    