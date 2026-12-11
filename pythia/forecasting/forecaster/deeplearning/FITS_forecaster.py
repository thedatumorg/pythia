import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)


base_T_map = {
    # Sub-daily: use daily seasonality
    'h': 24,     # hourly → 24 hours per day
    
    # Daily & weekly: use weekly for daily data
    'd': 7,      # daily → 7 days per week
    'D': 7,      # calendar day
    'b': 5,      # business day → 5 days per business week

    # Weekly: use yearly cycle
    'w': 52,     # ISO week → ~52 weeks per year
    'W': 52,     # calendar week
    'W-MON': 52,
    'W-TUE': 52,
    'W-WED': 52,
    'W-THU': 52,
    'W-FRI': 52,
    'W-SAT': 52,
    'W-SUN': 52,

    # Monthly/quarterly/annual: use yearly cycle
    'm': 12,     # month alias → 12 months per year
    'M': 12,     # calendar month
    'MS': 12,    # month start
    'BMS': 12,   # business month start
    'Q': 4,      # quarter → 4 per year
    'QS': 4,     # quarter start
    'BQS': 4,    # business quarter start

    # Yearly: unit seasonality
    'a': 1,      # annual
    'A': 1,      # calendar year
    'AS': 1,     # year start
    'BAS': 1,    # business year start
    'y': 1,      # annual alias
    'Y': 1,      # calendar year
    'YS': 1      # year start alias
}


def calculate_cut_freq(freq, H_order, seq_len, base_T=None):

    if base_T is None:
        if freq in base_T_map.keys():
            base_T = base_T_map[freq]
        else:
            base_T = 1

    cut_freq = int(min((seq_len // base_T + 1) * H_order + 10, seq_len // 2))
    cut_freq = max(cut_freq, 1)

    return cut_freq

@register("fits")
class FITSForecaster(DeepLearningForecaster):
    """
    FITS — Frequency-Interacting Time Series model with lightweight parameterization.

    Overview:
        FITS is a compact forecasting model designed to model time series using fewer 
        than 10k parameters. It operates by projecting input sequences into a structured 
        frequency domain and learning frequency interactions through a lightweight 
        hierarchical module. FITS emphasizes parameter efficiency while maintaining 
        competitive long-term forecasting performance, making it suitable for resource-
        constrained environments.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; not explicitly required by FITS.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the FITS model. Supported keys include:
        - model : str  
            Model identifier, e.g., "FITS".
        - H_order : int  
            The order of hierarchical frequency interactions.
        - batch_size : int  
        - loss : str  
            Loss function used during training (e.g., "MSE").
        - learning_rate : float  
        - norm : bool  
            Whether to apply normalization.
        - patience : int  
            Early stopping patience.
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - freq : str  
            Time series frequency indicator (e.g., "h").
        - lradj : str  
            Learning rate adjustment strategy.
        - factor : int  
            Model scaling factor.
        - activation : str  
            Activation function (e.g., "gelu").
        - dropout : float  
            Dropout rate.
        - lr : float  
            Additional learning rate parameter (depending on implementation).
        - num_epochs : int  
        - itr : int  
            Number of training iterations or repetitions.
        - distil : bool  
            Whether to apply distillation.
        - cut_freq : int  
            Frequency cutoff for spectral modeling.
        - train_mode : int  
            Training mode selection (implementation-dependent).
        - base_T : int  
            Base temporal period for frequency decomposition.
        - individual : bool  
            Whether each channel is modeled individually.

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
    .. [1] Xu, Z., Zeng, A., & Xu, Q. (2024).
           "FITS: Modeling Time Series with 10k Parameters."
           The Twelfth International Conference on Learning Representations (ICLR).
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
            "model": "FITS",
            "H_order": 6, 
            "batch_size": 64, 
            "horizon": 96, 
            "learning_rate": 0.0005, 
            "norm": True, 
            "patience": 20, 
            "embed": "timeF",
            "freq": "h",
            "lradj": "type1",
            "factor": 1,
            "activation": "gelu",
            "dropout": 0.1,
            "lr": 0.0001,
            "num_epochs": 100,
            "num_workers": 0,
            "itr": 1,
            "distil": True,
            "cut_freq": 0,
            "train_mode": 1,
            "base_T": 24,
            "individual": False,
        }, model_config)

        self.dataset_config = dataset_config
        
        self.model_config['freq'] = dataset_config['frequency']

        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.FITS import FITSModel

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 5)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        if self.model_config.get("cut_freq", 0) == 0:
            # self.model_config["cut_freq"] = int(self.seq_len // self.model_config.setdefault("base_T", 24) + 1) * self.model_config.setdefault("H_order", 6) + 10
            self.model_config["cut_freq"] = int(self.seq_len // self.model_config.setdefault("base_T", 24) + 1) * self.model_config.setdefault("H_order", 6) + 10

            # print("cut freq: ", self.model_config["cut_freq"])
            self.model_config["cut_freq"] = calculate_cut_freq(self.model_config.get('freq', 't'), 
                                                               self.model_config.setdefault("H_order", 6), 
                                                               self.seq_len, 
                                                               base_T=None)
            
            logger.debug('%s %s', "Tune cut freq: ", self.model_config["cut_freq"])

        configs = SimpleNamespace(
            seq_len=self.seq_len,
            horizon=self.pred_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            norm=self.model_config["norm"],
            embed=self.model_config["embed"],
            freq=self.model_config["freq"],
            factor=self.model_config["factor"],
            activation=self.model_config["activation"],
            dropout=self.model_config["dropout"],
            distil=self.model_config["distil"],
            cut_freq=self.model_config["cut_freq"],
            base_T=self.model_config["base_T"],
            individual=self.model_config["individual"],
            return_lowxy=self.model_config.get("return_lowxy", False)

        )
        
        model = FITSModel(configs).to(self.device)
        

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    