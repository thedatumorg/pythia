import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("autoformer")
class AutoFormerForecaster(DeepLearningForecaster):
    """
    Autoformer — Long-Term Time Series Forecaster using series decomposition and auto-correlation.

    Overview:
    Autoformer integrates a decomposition block with an auto-correlation mechanism to efficiently 
    learn trend and seasonal components. The encoder extracts long-range patterns, while the decoder 
    reconstructs future trends and periodicity, making Autoformer effective for long-horizon forecasting.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence provided to the model.
    label_len : int, default=48
        Context length used by the decoder for reconstruction.
    pred_len : int, default=96
        Forecast horizon.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects "cuda" 
        when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the Autoformer model. Supported keys include:
        - model : str  
            Model name identifier, e.g., "autoformer".
        - task_name : str  
            Forecasting task type, e.g., "long_term_forecast".
        - num_epochs : int  
            Number of training epochs.
        - learning_rate : float  
            Learning rate for optimization.
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
            Factor controlling decomposition behavior.
        - n_heads : int  
            Number of attention heads in the auto-correlation block.
        - d_model : int  
            Model hidden dimension.
        - d_ff : int  
            Hidden dimension of the feed-forward network.
        - dropout : float  
            Dropout rate applied across layers.
        - activation : str  
            Activation function used in feed-forward layers.
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - top_k : int  
            Number of dominant auto-correlation lags to select.
        - num_kernels : int  
            Number of convolutional kernels used in embedding (if applicable).
        - moving_avg : int  
            Window size for moving-average decomposition.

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
        Sampling strategy used in training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] H. Wu, J. Xu, J. Wang, M. Long. "Autoformer: Decomposition Transformers with 
       Auto-Correlation for Long-Term Series Forecasting". NeurIPS 2021.
    """

    def __init__(self, 
                 num_features,
                 seq_len=96,
                 label_len=48,
                 pred_len=96, 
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
        self.label_len = label_len
        self.pred_len = pred_len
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
            "model": "AutoFormer",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,                    
            "d_ff": 128, 
            "e_layers": 2, 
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

        from ...models.Autoformer import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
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
            moving_avg=self.model_config["moving_avg"]
        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 64)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    