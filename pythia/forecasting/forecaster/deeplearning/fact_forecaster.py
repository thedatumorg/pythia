import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)


@register("fact")
class FACTForecaster(DeepLearningForecaster):

    """
    FACT — joint time- and frequency-domain forecaster with 2D Inception convolution blocks.

    Overview:
        Embeds the look-back window, models it both in the time domain and in the frequency domain
        (real FFT, filtered, inverse FFT) and blends the two branches with weight ``core``; features are
        processed by multi-kernel dilated 2D Inception blocks (``num_kernels``, ``dilation``) before
        projection to the horizon, with optional instance normalisation (``use_norm``).

    Parameters
    ----------
    num_features : int, optional
        Number of channels per series.
    seq_len : int, default=96
        Length of the input (look-back) window.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Length of the decoder start-token segment; unused by models without a decoder.
    device : str, optional
        Torch device such as ``"cuda:0"`` or ``"cpu"``; chosen automatically if ``None``.
    model_config : dict, optional
        Model hyperparameters. Supported keys (default in brackets when the code sets one):
        - freq ["h"]
        - task_name ["long_term_forecast"]
        - d_model [128]
        - d_ff [256]
        - dropout [0.1]
        - embed ["timeF"]
        - use_norm [True]
        - dilation [[1, 2]]
        - num_kernels [6]
        - core [1.0]
        - learning_rate [1e-3]
        - num_epochs [10]
        - batch_size [16]
        - patience [3]
    dataset_config : dict, optional
        Dataset information, e.g. ``frequency`` (pandas offset alias used for the
        seasonal period and future timestamps). ``None`` is treated as ``{}``.
    inverse : bool, default=False
        Whether to inverse-transform normalised outputs back to the original scale.
    sampling : str, default="none"
        Sampling strategy for training windows.
    sampling_rate : float, default=1.0
        Fraction of training windows kept when a sampling strategy is used.
    verbose : bool, default=True
        Whether to log training and evaluation progress.
    random_state : int, default=42
        Random seed for reproducibility.
    """
    def __init__(
        self,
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
        random_state=42,
    ):
        self.num_features = num_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        self.dataset_config = dataset_config or {}

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "fact",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "patience": 3,
            "d_model": 128,
            "d_ff": 256,
            "dropout": 0.1,
            "embed": "timeF",
            "freq": "h",
            "use_norm": True,
            "dilation": [1, 2],
            "num_kernels": 6,
            "core": 0.5,
            # 1.0=time only, 0.0=freq only, otherwise hybrid   
        }, model_config)

        if "frequency" in self.dataset_config:
            self.model_config["freq"] = self.dataset_config["frequency"]

        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _initialize_model(self):
        from ...models.FACT import Model

        configs = SimpleNamespace(
            task_name=self.model_config.get("task_name", "long_term_forecast"),
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config.get("d_model", 128),
            d_ff=self.model_config.get("d_ff", 256),
            dropout=self.model_config.get("dropout", 0.1),
            embed=self.model_config.get("embed", "timeF"),
            freq=self.model_config.get("freq", "h"),
            use_norm=self.model_config.get("use_norm", True),
            dilation=self.model_config.get("dilation", [1, 2]),
            num_kernels=self.model_config.get("num_kernels", 6),
            core=self.model_config.get("core", 1.0),
            device=self.device,
        )

        model = Model(configs).to(self.device)

        self.learning_rate = self.model_config.setdefault("learning_rate", 1e-3)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.model_config.setdefault("freq", "h")

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model