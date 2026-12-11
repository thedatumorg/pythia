import torch
import torch.nn as nn
from types import SimpleNamespace

from ..base import register
from ...models.GPT4TS import GPT4TS
from .deeplearning_base import FoundationModelForecaster
import logging

logger = logging.getLogger(__name__)


class GPT4TSAdapter(nn.Module):
    def __init__(self, gpt4ts):
        super().__init__()
        self.gpt4ts = gpt4ts
        self._itr = 0

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        out = self.gpt4ts(x_enc, self._itr)
        self._itr += 1
        return out


@register("gpt4ts")
class GPT4TSForecaster(FoundationModelForecaster):
    """
    GPT4TS — Pretrained language-model-based architecture for general time series analysis.

    Overview:
        GPT4TS leverages a pretrained large language model (LLM) backbone to perform
        a wide range of time series forecasting tasks under the unified paradigm of
        sequence modeling.

    Parameters
    ----------
    num_features : int
        Number of input channels (univariate or multivariate).
    seq_len : int, default=96
        Length of input historical window.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Conditioning length (unused for GPT-based inference).
    device : str, optional
        Device name such as "cuda" or "cpu".

    model_config : dict, optional
        Dictionary of GPT4TS hyperparameters. Supported keys include:
        - model : str  
        - is_gpt : bool  
        - pretrain : bool  
        - freeze : bool  
        - stride : int  
        - patch_size : int  
        - d_model : int  
        - gpt_layers : int  
        - num_epochs : int  
        - batch_size : int  
        - patience : int  
        - learning_rate : float  

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to invert normalization on model outputs.
    sampling : str, default='none'
        Window sampling strategy used for training.
    sampling_rate : float, default=1.0
        Fraction of sampled windows used during training.
    verbose : bool, default=True
        Whether to print status logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Zhou, T., Niu, P., Wang, X., Sun, L., & Jin, R. (2023).
           *One Fits All: Power General Time Series Analysis by Pretrained LM.*  
           Advances in Neural Information Processing Systems (NeurIPS).
    """

    _tags = {"python_dependencies": ["einops", "transformers"]}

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
        Initialize the GPT4TS forecaster with dataset, model, and training parameters.
        
        Parameters:
        -----------
        num_features: int
            Number of dataset features
        seq_len: int
            Sequence length
        pred_len: int
            Prediction horizon
        label_len: int
            Label length (for encoder-decoder models; ignored here)
        device : str or torch.device
            Computing device
        model_config : dict
            Hyperparameter config for GPT4TS
        dataset_config : dict
            Dataset-related configs (e.g., num_features, frequency)
        verbose : bool
            Print debug info if True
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

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Default hyperparameters
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "gpt4ts",
            "task_name": "long_term_forecast",
            "batch_size": 64,
            "num_epochs": 10,
            "learning_rate": 0.001,
            "patch_size": 15,
            "stride": 8,
            "d_model": 768,
            "gpt_layers": 3,
            "is_gpt": True,
            "pretrain": True,
            "freeze": False,
        }, model_config)

        self.dataset_config = dataset_config

        self.model_config["freq"] = dataset_config.get("frequency", "t")

        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()


    def _initialize_model(self):
        cfg = self.model_config
        gpt4ts_configs = SimpleNamespace(
            is_gpt=cfg["is_gpt"],
            pretrain=cfg["pretrain"],
            freeze=cfg["freeze"],
            patch_size=cfg["patch_size"],
            stride=cfg["stride"],
            gpt_layers=cfg["gpt_layers"],
            d_model=cfg["d_model"],
            seq_len=self.seq_len,
            pred_len=self.pred_len,
        )

        device = self.device if hasattr(self, "device") else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        backbone = GPT4TS(gpt4ts_configs, device=device)
        model = GPT4TSAdapter(backbone).to(device)

        # Training hyperparams (reuse base's pattern)
        self.learning_rate = cfg["learning_rate"]
        self.num_epochs = cfg["num_epochs"]
        self.batch_size = cfg["batch_size"]
        self.patience = cfg["patience"]
        self.freq = self.dataset_config.setdefault("frequency", 't')
        self.scaler = None
        if self.verbose:
            logger.debug(f"Model: GPT4TS({GPT4TSAdapter.__name__})")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model