import torch
import torch.nn as nn

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

class _ChannelIndependentNBeats(nn.Module):
    """N-BEATS is univariate: map (B, L, C) to (B*C, L), forecast, and map back to (B, H, C), so the
    model fits the base class's training / prediction loops (and its quantile head)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x_enc, *args, **kwargs):
        B, L, C = x_enc.shape
        _, forecast = self.net(x_enc.permute(0, 2, 1).reshape(B * C, L))   # (B*C, H)
        return forecast.reshape(B, C, -1).permute(0, 2, 1)                 # (B, H, C)


@register("nbeats", "n-beats")
class NBeatsForecaster(DeepLearningForecaster):
    """
    N-BEATS — Neural Basis Expansion Analysis for interpretable forecasting.

    N-BEATS is a deep forecasting architecture built from stacks of fully connected 
    blocks that learn trend and seasonal basis expansions in a purely MLP-based, 
    backward–forward residual framework.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Provided for API compatibility; N-BEATS does not use decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster 
        selects "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the N-BEATS model. Supported keys include:

        - ``model`` (str): Model identifier, e.g., "nbeats".
        - ``num_epochs`` (int): Training iterations.
        - ``learning_rate`` (float): Optimizer learning rate.
        - ``batch_size`` (int): Training batch size.
        - ``loss`` (str): Loss function to optimize (e.g., "mse").
        - ``nb_blocks_per_stack`` (int): Number of blocks per stack.
        - ``thetas_dim`` (list of int): Dimensionality of basis parameters.
        - ``share_weights_in_stack`` (bool): Whether blocks share weights.
        - ``hidden_layer_units`` (int): Hidden dimension of FC layers.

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
        Fraction of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Oreshkin, B., Carpov, D., Chapados, N., & Bengio, Y. (2020).
           "N-BEATS: Neural Basis Expansion Analysis for Interpretable Time 
           Series Forecasting." International Conference on Learning 
           Representations (ICLR).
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
            "model": "nbeats",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "batch_size": 32,
            "loss": "mse",
            "optimizer": "adam",
            "nb_blocks_per_stack": 3,
            "thetas_dim": [4, 8],
            "share_weights_in_stack": False,
            "hidden_layer_units": 256
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.Nbeats import NBeatsNet

        configs = SimpleNamespace(
            device=self.device,
            backcast_length=self.seq_len,
            forecast_length=self.pred_len,
            nb_blocks_per_stack=self.model_config.setdefault("nb_blocks_per_stack", 3),
            thetas_dim=tuple(self.model_config.setdefault("thetas_dim", (4,8))),
            share_weights_in_stack=self.model_config.setdefault("share_weights_in_stack", False),
            hidden_layer_units=self.model_config.setdefault("hidden_layer_units", 256)
        )
        
        configs_dict = vars(configs)

        model = _ChannelIndependentNBeats(NBeatsNet(**configs_dict)).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')
        self.loss_type = self.model_config.setdefault("loss", "mse")
        self.opt_type = self.model_config.setdefault("optimizer", "adam")

        self.scaler = None
        self.lradj_type = "type3"  # constant learning rate, as N-BEATS has always been trained here

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model

    def channel_ind_mapping(self, X):
        """Mapping the variate channels to the batch size dimension"""
        B, L, C = X.shape
        X = X.permute(0, 2, 1).reshape(B * C, L)
        return X
