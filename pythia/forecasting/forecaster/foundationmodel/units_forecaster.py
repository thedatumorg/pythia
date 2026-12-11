import torch
import torch.nn as nn
from types import SimpleNamespace
from ..base import register
from .deeplearning_base import FoundationModelForecaster
from ...models.UniTS import Model as UniTSCore
import logging

logger = logging.getLogger(__name__)

class UniTSAdapter(nn.Module):
    def __init__(self, core: UniTSCore, pred_len: int):
        super().__init__()
        self.core = core
        self.pred_len = pred_len

    def forward(self, batch_x: torch.Tensor, batch_x_mark=None, dec_inp=None, batch_y_mark=None):
        y: torch.Tensor = self.core(
            x_enc=batch_x,
            x_mark_enc=batch_x_mark,
            task_id=0,
            task_name='long_term_forecast',
        )
        y = y[:, -self.pred_len:, :]
        return y


@register("units")
class UniTSForecaster(FoundationModelForecaster):

    """
    UniTS — A unified transformer-based architecture for generalized time series forecasting.

    Overview:
        UniTS is designed as a universal forecasting model capable of adapting across
        diverse time-series domains using a lightweight prompt-based framework.
        It employs token-level masking, patch-based tokenization, and a transformer
        encoder to jointly learn temporal dynamics and domain-invariant structure.
        With flexible masking ratios, prompt tokens, and efficient attention layers,
        UniTS provides strong generalization and robust forecasting performance
        without requiring domain-specific architectural changes.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Input sequence length.
    pred_len : int, default=96
        Forecasting horizon.
    label_len : int, default=0
        Optional conditioning length.
    device : str, optional
        "cuda" or "cpu". Automatically selected if None.

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - prompt_num : int  
        - patch_len : int  
        - stride : int  
        - dropout : float  
        - num_layers : int  
        - d_model : int  
        - n_heads : int  
        - right_prob : float  
        - min_mask_ratio : float  
        - max_mask_ratio : float  
        - d_ff : int  
        - enc_in : int  
        - batch_size : int  

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").

    inverse : bool, default=False
        Whether to invert normalization during output reconstruction.
    sampling : str, default="none"
        Window sampling strategy.
    sampling_rate : float, default=1.0
        Fraction of sampled windows used for training.
    verbose : bool, default=True
        Whether to print training progress messages.
    random_state : int, default=42
        Seed for reproducibility.

    References
    ----------
    .. [1] Gao, S., Koker, T., Queen, O., Hartvigsen, T., Tsiligkaridis, T., & Zitnik, M. (2024).
           *UniTS: Building a Unified Time Series Model.*  
           arXiv preprint arXiv:2403.00131.
    """

    _tags = {"python_dependencies": ["timm"]}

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
        self.label_len = label_len
        self.pred_len = pred_len
        self.device = torch.device('cuda' if (device is None and torch.cuda.is_available()) else (device or 'cpu'))
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "units",
            "task_name": "long_term_forecast",
            "wrapper_function_name": "run_deeplearning_base",
            "num_epochs": 10,
            "learning_rate": 3e-4,
            "batch_size": 32,
            "patience": 3,
            "d_model": 256,
            "n_heads": 8,
            "e_layers": 4,
            "dropout": 0.1,
            "patch_len": 16,
            "stride": 16,
            "prompt_num": 4,
        }, model_config)
        self.dataset_config = dataset_config or {}
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.verbose = verbose
        self.random_state = random_state
        self.results = None

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _initialize_model(self):
        raw_dataset_name = self.dataset_config["dataset"]
        safe_dataset_name = raw_dataset_name.replace(".", "_")

        mc = self.model_config
        d_model   = mc.get("d_model", 256)
        n_heads   = mc.get("n_heads", 8)
        e_layers  = mc.get("num_layers", mc.get("e_layers", 4))
        dropout   = mc.get("dropout", 0.1)
        patch_len = mc.get("patch_len", 16)
        stride    = mc.get("stride", patch_len) 
        prompt_num= mc.get("prompt_num", 4)
        right_prob     = mc.get("right_prob", 0.5)
        min_mask_ratio = mc.get("min_mask_ratio", 0.2)
        max_mask_ratio = mc.get("max_mask_ratio", 0.6)
        d_ff      = mc.get("d_ff", 4 * d_model)

        configs_list = [
            (
                "forecast_task",
                {
                    "dataset": safe_dataset_name,
                    "task_name": "long_term_forecast",
                    "enc_in": self.num_features,
                    "seq_len": self.seq_len,
                    "pred_len": self.pred_len,
                },
            )
        ]

        args = SimpleNamespace(
            prompt_num=prompt_num,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            dropout=dropout,
            patch_len=patch_len,
            stride=stride,
            right_prob=right_prob,
            min_mask_ratio=min_mask_ratio,
            max_mask_ratio=max_mask_ratio,
            d_ff=d_ff,
        )

        core = UniTSCore(args=args, configs_list=configs_list, pretrain=False)

        model = UniTSAdapter(core=core, pred_len=self.pred_len).to(self.device)

        self.learning_rate = mc.setdefault("learning_rate", 3e-4)
        self.num_epochs    = mc.setdefault("num_epochs", 10)
        self.batch_size    = mc.setdefault("batch_size", 32)
        self.patience      = mc.setdefault("patience", 3)
        self.freq          = self.dataset_config.setdefault("frequency", 'h')

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
