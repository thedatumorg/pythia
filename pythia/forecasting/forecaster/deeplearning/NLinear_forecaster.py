import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("nlinear")
class NLinearForecaster(DeepLearningForecaster):
    """
    NLinear — Normalization-based linear model for efficient forecasting.

    NLinear is a simplified linear model that removes seasonal components 
    through normalization by the final value of the input sequence, enabling 
    stable long-term forecasting with a lightweight architecture.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for API compatibility; NLinear does not use decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster 
        selects "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the NLinear model. Supported keys include:

        - ``model`` (str): Model identifier, e.g., "nlinear".
        - ``task_name`` (str): The specific forecasting task.
        - ``batch_size`` (int): Training batch size.
        - ``num_epochs`` (int): Training iterations.
        - ``individual`` (bool): Whether each channel uses its own linear projection.
        - ``enc_in`` (int): Input dimension.
        - ``learning_rate`` (float): Optimizer learning rate.

        See ``pythia.forecasting.default_model_config(name)`` 
        for an example configuration.
    dataset_config : dict, optional
        Dataset configuration containing keys such as:

        - ``dataset`` (str): Name or identifier of the dataset.
        - ``frequency`` (str): Sampling frequency (e.g., "h").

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
    .. [1] Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023).
           "Are Transformers Effective for Time Series Forecasting?"
           Proceedings of the AAAI Conference on Artificial Intelligence.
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
            "model": "nlinear",
            "task_name": "long_term_forecast",
            "batch_size": 32,
            "num_epochs": 10,
            "individual": True,
            "enc_in": 1,
            "learning_rate": 0.001
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.NLinear import Model

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            num_features=self.num_features,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            label_len=self.label_len,
            individual=self.model_config.get('individual', True),
            enc_in=self.model_config.get('enc_in', self.num_features),
            d_model=self.model_config.get('d_model', 512),                        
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
    