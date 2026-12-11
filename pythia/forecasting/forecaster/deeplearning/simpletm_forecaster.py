import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster
from ..base import register
import logging

logger = logging.getLogger(__name__)


@register("simpletm", "simple_tm")
class SimpleTMForecaster(DeepLearningForecaster):
    """
    SimpleTM — lightweight Transformer with wavelet-based tokenisation and geometric attention.

    Overview:
        Decomposes each series with a learnable wavelet transform (``kernel_size``, ``requires_grad``) and
        mixes tokens with a geometric-product attention (``alpha``, ``geomattn_dropout``) in a small
        encoder, giving a simple yet strong long-horizon forecaster.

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
        - e_layers [2]
        - d_model [128]
        - d_ff [256]
        - dropout [0.1]
        - factor [5]
        - activation ["gelu"]
        - embed ["timeF"]
        - output_attention [False]
        - use_norm [True]
        - geomattn_dropout [0.1]
        - alpha [1.0]
        - kernel_size [None]
        - requires_grad [False]
        - wv ["db2"]
        - m [2]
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

    _tags = {"python_dependencies": ["PyWavelets"]}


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
            "model": "simpletm",
            "num_epochs": 10,
            "batch_size": 16,
            "learning_rate": 1e-3,
            "patience": 3,
            "e_layers": 2,
            "d_model": 128,
            "d_ff": 256,
            "dropout": 0.1,
            "factor": 5,
            "activation": "gelu",
            "embed": "timeF",
            "freq": "h",
            "output_attention": False,
            "use_norm": True,
            "geomattn_dropout": 0.1,
            "alpha": 1.0,
            "kernel_size": None,
            "requires_grad": False,
            "wv": "db2",
            "m": 2,
        }, model_config)

        if "frequency" in self.dataset_config:
            self.model_config["freq"] = self.dataset_config["frequency"]

        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _initialize_model(self):
        # ⚠️ update this path to where your SimpleTM model file actually lives
        from ...models.SimpleTM import Model

        configs = SimpleNamespace(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            label_len=self.label_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            e_layers=self.model_config.get("e_layers", 2),
            d_model=self.model_config.get("d_model", 128),
            d_ff=self.model_config.get("d_ff", 256),
            dropout=self.model_config.get("dropout", 0.1),
            factor=self.model_config.get("factor", 5),
            activation=self.model_config.get("activation", "gelu"),
            embed=self.model_config.get("embed", "timeF"),
            freq=self.model_config.get("freq", "h"),
            output_attention=self.model_config.get("output_attention", False),
            use_norm=self.model_config.get("use_norm", True),
            geomattn_dropout=self.model_config.get("geomattn_dropout", 0.1),
            alpha=self.model_config.get("alpha", 1.0),
            kernel_size=self.model_config.get("kernel_size", None),
            requires_grad=self.model_config.get("requires_grad", False),
            wv=self.model_config.get("wv", "db2"),
            m=self.model_config.get("m", 2),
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