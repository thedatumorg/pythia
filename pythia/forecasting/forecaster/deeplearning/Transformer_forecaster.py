import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("transformer")
class TransformerForecaster(DeepLearningForecaster):
    """
    Transformer — Self-attention based architecture for sequence-to-sequence
    time series forecasting.

    Overview:
        This model applies the classical Transformer encoder–decoder architecture
        to long-term time series forecasting. Using multi-head self-attention,
        positional embeddings, and feed-forward blocks, the Transformer captures
        both local and global temporal dependencies without relying on recurrence
        or convolution.

        The model follows the original formulation introduced in “Attention Is All
        You Need,” adapted for forecasting tasks using temporal embeddings and
        autoregressive decoding.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    seq_len : int, default=96
        Length of the historical input window.
    pred_len : int, default=96
        Prediction horizon.
    label_len : int, default=0
        Decoder context length for autoregressive forecasting.
    device : str, optional
        Device identifier such as "cuda" or "cpu". If None, automatically selects
        GPU when available.

    model_config : dict, optional
        Dictionary of model hyperparameters. Supported keys include:
        - model : str  
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - seq_len : int  
        - label_len : int  
        - pred_len : int  
        - d_model : int  
        - e_layers : int  
        - d_layers : int  
        - enc_in : int  
        - dec_in : int  
        - c_out : int  
        - dropout : float  
        - batch_size : int  
        - embed : str  
        - freq : str  
        - n_heads : int  
        - d_ff : int  
        - activation : str  
        - factor : int  

        See ``pythia.forecasting.default_model_config(name)`` for example usages.

    dataset_config : dict, optional
        Dataset metadata such as frequency or normalization settings.

    inverse : bool, default=False
        Whether to apply inverse normalization to predictions.
    sampling : str, default='none'
        Window sampling strategy.
    sampling_rate : float, default=1.0
        Fraction of sampled windows when sampling is enabled.
    verbose : bool, default=True
        Whether to print training logs.
    random_state : int, default=42
        Seed for reproducibility.

    References
    ----------
    .. [1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L.,
           Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).
           *Attention Is All You Need.*  
           Advances in Neural Information Processing Systems (NeurIPS).
    """

    _tags = {"python_dependencies": ["einops", "reformer-pytorch"]}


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

        # Device setup
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))

        # Default model configuration
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "transformer",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,
            "seq_len": 96,
            "label_len": 48,
            "pred_len": 96,
            "d_model": 512,
            "e_layers": 2,
            "d_layers": 1,
            "factor": 3,
            "enc_in": 7,
            "dec_in": 7,
            "c_out": 7,
            "dropout": 0.1,
            "batch_size": 32,
            "embed": "timeF",
            "freq": "h", 
            "n_heads": 8,
            "d_ff": 2048,
            "activation": "gelu",
            "factor": 1
        }, model_config)

        self.dataset_config = dataset_config or {}
        self.results = None
        self.model_config["freq"] = dataset_config.get("frequency", "t")


        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the Transformer model."""

        from ...models.Transformer import Model

        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config["d_model"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            dropout=self.model_config["dropout"],
            factor=self.model_config["factor"],
            embed=self.model_config["embed"],
            freq=self.model_config["freq"],
            n_heads=self.model_config["n_heads"],
            d_ff=self.model_config["d_ff"],
            activation=self.model_config["activation"],
            device=self.device
        )

        model = Model(configs).to(self.device)

        # Training parameters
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


# Backward-compatible alias (old class name)
Transformer_forecaster = TransformerForecaster
