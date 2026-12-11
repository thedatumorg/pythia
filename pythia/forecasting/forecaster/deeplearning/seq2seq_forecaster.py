import torch
from types import SimpleNamespace
from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("seq2seq")
class Seq2seqForecaster(DeepLearningForecaster):
    """
    Seq2Seq — Encoder–decoder recurrent architecture for time series forecasting.

    Overview:
        The Seq2Seq model uses a two-stage encoder–decoder architecture commonly applied 
        to sequence modeling tasks. The encoder processes the historical input sequence 
        and compresses its temporal information into a hidden representation. The decoder 
        then generates future predictions autoregressively or in parallel based on this 
        representation.  

        This structure enables flexible handling of variable-length inputs and outputs, 
        making Seq2Seq models suitable for long-term forecasting tasks where capturing 
        temporal dependencies is essential.

    Parameters
    ----------
    num_features : int
        Number of input time series channels.
    seq_len : int, default=96
        Length of the encoder input sequence.
    label_len : int, default=0
        Decoder conditioning length (kept for API compatibility).
    pred_len : int, default=96
        Number of future steps to forecast.
    device : str, optional
        Device identifier such as "cuda" or "cpu". If None, the system automatically 
        selects "cuda" when available, otherwise defaults to "cpu".

    model_config : dict, optional
        Configuration parameters for the Seq2Seq model. Supported keys include:
        - model : str  
            Model identifier, e.g., "seq2seq".
        - task_name : str  
        - num_epochs : int  
        - hid_dim : int  
            Hidden size of encoder and decoder RNN layers.
        - num_layers : int  
            Number of stacked RNN layers in both encoder and decoder.
        - dropout : float  
            Dropout probability in RNN layers.
        - learning_rate : float  
        - batch_size : int  
        - d_model : int  
            Embedding dimension for temporal features.
        - d_ff : int  
            Hidden dimension for feed-forward submodules.
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - top_k : int  
        - num_kernels : int  
        - enc_in : int  
            Input dimension.
        - c_out : int  
            Output dimension.

        See ``pythia.forecasting.default_model_config(name)`` for examples.

    dataset_config : dict, optional
        Dataset configuration specifying dataset name, frequency, and other metadata.

    inverse : bool, default=False
        Whether to apply inverse transformation to outputs.
    sampling : str, default='none'
        Training sample selection strategy.
    sampling_rate : float, default=1.0
        Proportion of samples used when sampling is enabled.
    verbose : bool, default=True
        Whether to print logs during training and evaluation.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(self,
                 num_features,
                 seq_len=96,
                 label_len=0,
                 pred_len=96, 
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
        self.label_len = label_len
        self.pred_len = pred_len
        self.verbose = verbose
        self.inverse = inverse
        self.sampling = sampling
        self.sampling_rate = sampling_rate
        self.random_state = random_state
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else torch.device(device)
            
        # class defaults, overridden by configs/model_config.json and then by the keys passed in model_config
        self.model_config = self._resolve_model_config({
            "model": "seq2seq",
            "task_name": "long_term_forecast",
            "num_epochs": 5,
            "hid_dim": 64,
            "num_layers": 2,  
            "dropout": 0.2,                       
            "learning_rate": 0.001,
            "batch_size": 16,
            # optional compatibility fields
            "d_model": 64,
            "d_ff": 128,
            "embed": "timeF",
            "top_k": 5,
            "num_kernels": 3,
            "enc_in": 1,
            "c_out": 1,
        }, model_config)

        self.dataset_config = dataset_config or {
            "num_features": 1,
            "frequency": 'h',
            "task_name": "forecast"
        }

        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _initialize_model(self):
        """Initialize the Seq2Seq model using model_config and dataset_config."""

        from ...models.Seq2seq import Model

        configs = SimpleNamespace(
            task_name=self.model_config["task_name"],
            seq_len=self.seq_len,
            label_len=self.label_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            c_out=self.num_features,
            hid_dim=self.model_config["hid_dim"],
            d_model=self.model_config.get("d_model", 64),
            d_ff=self.model_config.get("d_ff", 128),
            e_layers=self.model_config["num_layers"],
            dropout=self.model_config["dropout"],
            embed=self.model_config.get("embed", "timeF"),
            freq=self.dataset_config.get("frequency", "h"),
            top_k=self.model_config.get("top_k", 5),
            num_kernels=self.model_config.get("num_kernels", 3)
        )

        model = Model(
            input_dim=configs.enc_in,
            output_dim=configs.c_out,
            hid_dim=configs.hid_dim,
            num_layers=configs.e_layers,
            dropout=configs.dropout,
            device=self.device,
            configs=configs
        ).to(self.device)

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 5)
        self.batch_size = self.model_config.setdefault("batch_size", 16)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", "t")

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model