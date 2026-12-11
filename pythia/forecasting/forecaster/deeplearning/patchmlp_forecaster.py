import torch
import torch.nn as nn
from types import SimpleNamespace
from ..base import register
from .deeplearning_base import DeepLearningForecaster
from ...models.PatchMLP import PatchMLPModel
import logging

logger = logging.getLogger(__name__)


class PatchMLPAdapter(nn.Module):
    def __init__(self, patchmlp_model: PatchMLPModel, pred_len: int):
        super().__init__()
        self.model = patchmlp_model
        self.pred_len = pred_len

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x_enc: (B, L, C)
        y = self.model(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)  # (B, L_out, C)
        y = y[:, : self.pred_len, :]
        return y


@register("patchmlp")
class PatchMLPForecaster(DeepLearningForecaster):
    """
    PatchMLP — Patch-based multilayer perceptron architecture for long-term 
    time series forecasting.

    Overview:
        PatchMLP reformulates time series forecasting as a patch-level learning task. 
        Instead of processing raw temporal points, the model segments the input 
        sequence into fixed-length patches and applies MLP layers to learn 
        representations at the patch granularity. This design reduces sequence 
        length, improves computational efficiency, and enables the network to 
        capture mid-range temporal patterns more effectively than 
        point-wise MLP or convolutional models. PatchMLP has shown strong 
        performance in long-horizon forecasting with minimal architectural overhead.

    Parameters
    ----------
    num_features : int
        Number of input channels in the multivariate time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; PatchMLP does not use decoder labels.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects
        "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the PatchMLP model. Supported keys include:
        - model : str  
            Model identifier, e.g., "patchmlp".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - batch_size : int  
        - d_model : int  
            Dimensionality of patch-level hidden features.
        - e_layers : int  
            Number of MLP layers applied at the patch level.
        - output_attention : bool  
            PatchMLP does not use attention; maintained for API compatibility.
        - use_norm : bool  
            Whether to apply normalization before patch processing.

        See ``pythia.forecasting.default_model_config(name)``  
        for an example configuration.

    dataset_config : dict, optional  
        Dataset configuration containing fields such as:
        - dataset : str  
        - frequency : str  

    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Tang, P., & Zhang, W. (2025).
           "Unlocking the Power of Patch: Patch-Based MLP for Long-Term Time Series Forecasting."
           Proceedings of the AAAI Conference on Artificial Intelligence, 39(12), 12640–12648.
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

        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state

        # Device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Default model parameters
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "patchmlp",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 1e-3,
            "batch_size": 32,
            "d_model": 512,
            "e_layers": 4,
            "output_attention": False,
            "use_norm": True,
        }, model_config)

        # Dataset configuration
        self.dataset_config = dataset_config or {}
        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        # Initialize
        self.model = self._initialize_model()

    def _initialize_model(self):
        mc = self.model_config
        configs = SimpleNamespace(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            d_model=mc.get("d_model", 512),
            e_layers=mc.get("e_layers", 4),
            enc_in=self.num_features,
            output_attention=mc.get("output_attention", False),
            use_norm=mc.get("use_norm", True),
        )

        # Initialize model
        backbone = PatchMLPModel(configs).to(self.device)
        model = PatchMLPAdapter(backbone, pred_len=self.pred_len).to(self.device)

        # Training hyperparameters
        self.learning_rate = self.model_config.setdefault("learning_rate", 1e-3)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 32)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 'h')

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model