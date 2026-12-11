import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("timesnet")
class TimesNetForecaster(DeepLearningForecaster):
    """
    TimesNet — Temporal 2D-Variation Modeling for long-term time series forecasting.

    Overview:
        TimesNet introduces a unified temporal 2D-variation modeling framework that 
        maps 1D time series into structured 2D representations, enabling the model 
        to capture periodic, seasonal, and trend-related temporal patterns more 
        effectively than traditional sequence models.

        The architecture decomposes each time series into temporal patches and applies 
        specialized 2D convolutional operators to extract multiscale variations, 
        achieving strong generalization across diverse forecasting horizons. TimesNet 
        has demonstrated state-of-the-art performance on multiple general-purpose 
        time-series benchmarks.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the input look-back window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Decoder conditioning length (unused in TimesNet).
    device : str, optional
        Device identifier such as "cuda" or "cpu". If None, automatically selects
        "cuda" when available.

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - d_model : int  
        - d_ff : int  
        - e_layers : int  
        - d_layers : int  
        - dropout : float  
        - embed : str  
        - top_k : int  
        - num_kernels : int  
        - enc_in : int  
        - c_out : int  
        - batch_size : int  
        - patience : int  

        See ``pythia.forecasting.default_model_config(name)`` for example setups.

    dataset_config : dict, optional
        Dataset-level metadata such as frequency, scaling, or normalization settings.

    inverse : bool, default=False
        Whether to apply inverse transformation on model outputs.
    sampling : str, default='none'
        Strategy for sampling training windows.
    sampling_rate : float, default=1.0
        Proportion of sampled windows when sampling is enabled.
    verbose : bool, default=True
        If True, prints training progress messages.
    random_state : int, default=42
        Seed for reproducibility.

    References
    ----------
    .. [1] Wu, H., Hu, T., Liu, Y., Zhou, H., Wang, J., & Long, M. (2023).
           "TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis."
           International Conference on Learning Representations (ICLR).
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
            "model": "timesnet",
            'task_name': "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "d_model": 16,                    
            "d_ff": 32, 
            "e_layers": 2,
            "d_layers": 1,                     
            "dropout": 0.1,                       
            "embed": "timeF", 
            "top_k": 5, # need to change when the ts length is small
            "num_kernels": 6, # original is 3
            "enc_in": 7, # number of feature/channel
            "c_out": 7, # number of feature/channel
            "batch_size": 32,
            "patience": 3,
            "e_layers": 2
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.TimesNet import Model
        top_k=self.model_config["top_k"]
        adjusted_top_k = top_k
        # if self.dataset_config["dataset"] == "Tourism(Yearly)":
        #     adjusted_top_k = 1
        # else:
        #     adjusted_top_k = top_k


        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            dropout=self.model_config["dropout"],
            embed=self.model_config["embed"],
            freq=self.dataset_config["frequency"],
            top_k=adjusted_top_k,
            num_kernels=self.model_config["num_kernels"],
            c_out=self.num_features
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
    