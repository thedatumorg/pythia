import torch

from types import SimpleNamespace

from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("duet")
class DuetForecaster(DeepLearningForecaster):
    """
    DUET — Dual-branch mixture-of-experts forecaster for long-term multivariate time series prediction.

    Overview:
    DUET addresses heterogeneous temporal patterns and complex cross-channel 
    relationships in multivariate time series by introducing dual clustering 
    across the temporal and channel dimensions. A Temporal Clustering Module (TCM) 
    groups time series segments into fine-grained temporal distributions and 
    applies specialized pattern extractors to capture their intrinsic dynamics. 
    Complementarily, a Channel Clustering Module (CCM) performs soft clustering 
    in the frequency domain to model inter-channel dependencies while mitigating 
    noise through sparsification. By integrating TCM and CCM, DUET effectively 
    captures both temporal heterogeneity and channel interactions, enabling 
    state-of-the-art long-term multivariate forecasting performance.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; not explicitly used in DUET.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the DUET model. Supported keys include:
        - model : str  
            Model identifier, e.g., "DUET".
        - task_name : str  
            Forecasting task type, e.g., "long_term_forecast".
        - num_epochs : int  
            Number of training epochs.
        - learning_rate : float  
            Learning rate for optimization.
        - d_ff : int  
            Hidden size of the feed-forward layers.
        - d_model : int  
            Hidden dimension of the model.
        - e_layers : int  
            Number of encoder layers.
        - factor : int  
            Auxiliary factor used in decomposition or expert routing.
        - batch_size : int  
            Training batch size.
        - fc_dropout : float  
            Dropout rate applied in fully connected layers.
        - k : int  
            Top-k experts selected by the gating mechanism.
        - lradj : str  
            Learning rate adjustment strategy (e.g., "type1").
        - n_heads : int  
            Number of attention heads (if attention is used in the architecture).
        - norm : bool  
            Whether to apply normalization layers.
        - num_experts : int  
            Number of experts used in the MoE structure.
        - patch_len : int  
            Length of patches in patch-based encoding.
        - dropout : float  
            General dropout rate throughout the model.
        - CI : int  
            Channel interaction (CI) configuration flag.
        - noisy_gating : bool  
            Whether to use noisy gating (Switch Transformer–style).
        - moving_avg : int  
            Window size for moving-average decomposition.
        - hidden_size : int  
            Hidden size of auxiliary MLP layers.
        - freq : str  
            Time series frequency indicator (e.g., "h").
        - activation : str  
            Activation function (e.g., "gelu").
        - output_attention : int  
            Whether to return attention maps (0/1).
        - stride : int  
            Stride used in patch extraction.
        - period_len : int  
            Length of periodic segments modeled by DUET.
        - patience : int  
            Early stopping patience during training.

        See ``pythia.forecasting.default_model_config(name)``  
        for an example configuration.

    dataset_config : dict, optional
        Dataset configuration containing keys such as:
        - dataset : str  
            Dataset name or identifier.
        - frequency : str  
            Sampling frequency (e.g., "Y", "M", "D", "H").
    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Sampling strategy used during training dataset construction.
    sampling_rate : float, default=1.0
        Fraction of samples to select when a sampling strategy is used.
    verbose : bool, default=True
        Whether to print training and evaluation logs.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Qiu, X., Wu, X., Lin, Y., Guo, C., Hu, J., & Yang, B. (2025).
       "DUET: Dual Clustering Enhanced Multivariate Time Series Forecasting."
       Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD), 1185–1196.
    """

    _tags = {"python_dependencies": ["einops"]}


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
            "model": "DUET",
            "task_name": "long_term_forecast",
            "num_epochs": 100,
            "learning_rate": 0.0005,                    
            "d_ff": 512,
            "d_model": 512, 
            "e_layers": 2,   
            "factor": 3, 
            "batch_size": 32,
            "fc_dropout": 0.1,
            "k": 1,
            "lradj": "type1", 
            "n_heads": 1, 
            "norm": True, 
            "num_experts": 2, 
            "patch_len": 48,
            "dropout": 0.5,
            "CI": 1,
            "noisy_gating": True,
            "moving_avg": 25,
            "patience": 5
        }, model_config)

        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.duet import DUETModel

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 5)
        self.freq = self.dataset_config.setdefault("frequency", 't')

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            horizon=self.pred_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            d_ff=self.model_config["d_ff"],
            d_model=self.model_config["d_model"],
            e_layers=self.model_config["e_layers"],
            factor=self.model_config["factor"],
            fc_dropout=self.model_config["fc_dropout"],
            k=self.model_config["k"],
            lradj=self.model_config["lradj"],
            n_heads=self.model_config["n_heads"],
            norm=self.model_config["norm"],
            num_experts=self.model_config["num_experts"],
            patch_len=self.model_config["patch_len"],
            dropout=self.model_config["dropout"],
            CI=self.model_config["CI"],
            noisy_gating=self.model_config["noisy_gating"],
            moving_avg=self.model_config["moving_avg"],
            hidden_size=self.model_config["hidden_size"],
            freq=self.freq,
            activation=self.model_config["activation"],
            output_attention=self.model_config["output_attention"],
            stride=self.model_config["stride"],
            period_len=self.model_config["period_len"],
            return_L_importance=False
        )
        
        model = DUETModel(configs).to(self.device)
        
        

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    