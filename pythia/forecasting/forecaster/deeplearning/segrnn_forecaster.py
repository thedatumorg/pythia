import math

import torch

from types import SimpleNamespace

from ..base import register
from .deeplearning_base import DeepLearningForecaster
import logging

logger = logging.getLogger(__name__)


@register("segrnn", "seg_rnn")
class SegRNNForecaster(DeepLearningForecaster):
    """
    SegRNN — Segment Recurrent Neural Network for long-term time series forecasting.

    Overview:
        SegRNN introduces a *segment-wise recurrent modeling* approach that partitions 
        long input sequences into fixed-length segments (patches) and applies recurrent 
        modeling over these segment embeddings rather than individual time steps.  

        This hierarchical design reduces sequence length, alleviates RNN memory bottlenecks, 
        and enables the model to capture long-range temporal dependencies more efficiently.  
        SegRNN further integrates decomposition methods, optional downsampling, and 
        channel-independent processing to improve performance on complex long-horizon 
        forecasting tasks.

    Parameters
    ----------
    num_features : int
        Number of input features (channels).
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Included for compatibility; decoder labels are not explicitly required.
    patch_len : int, default=16
        Segment (patch) length used for segment-level recurrent modeling.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, automatically selects
        "cuda" when available, otherwise "cpu".

    model_config : dict, optional
        Configuration parameters for the SegRNN model. Supported keys include:
        - model : str  
            Model identifier, e.g., "segrnn".
        - task_name : str  
        - num_epochs : int  
        - learning_rate : float  
        - d_ff : int  
            Feed-forward expansion dimension.
        - e_layers : int  
            Number of encoder layers.
        - d_layers : int  
            Number of decoder layers.
        - factor : int  
        - n_heads : int  
        - d_model : int  
            Model hidden dimension.
        - dropout : float  
        - activation : str  
        - embed : str  
            Embedding strategy (e.g., "timeF").
        - down_sampling_layers : int  
        - down_sampling_window : int  
        - down_sampling_method : str  
        - batch_size : int  
        - top_k : int  
        - num_kernels : int  
        - channel_independence : int  
        - decomp_method : str  
            Decomposition method (e.g., "moving_avg").
        - moving_avg : int  
        - patience : int  
        - use_norm : int  

        See ``pythia.forecasting.default_model_config(name)``  
        for example configurations.

    dataset_config : dict, optional  
        Dataset-level metadata such as dataset name and frequency.

    inverse : bool, default=False
        Whether to apply inverse normalization to model outputs.
    sampling : str, default='none'
        Strategy for sampling training windows.
    sampling_rate : float, default=1.0
        Fraction of samples kept during sampling.
    verbose : bool, default=True
        Whether to display logs during training and evaluation.
    random_state : int, default=42
        Random seed for reproducibility.

    References
    ----------
    .. [1] Lin, S., Lin, W., Wu, W., Zhao, F., Mo, R., & Zhang, H. (2023).
           "SegRNN: Segment Recurrent Neural Network for Long-Term Time Series Forecasting."
           arXiv:2308.11200.
    """

    def __init__(self, 
                 num_features,
                 seq_len=96,
                 pred_len=96, 
                 label_len=0,
                 patch_len=16,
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
        self.patch_len = patch_len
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
            "model": "SegRNN",
            "task_name": "long_term_forecast",
            "num_epochs": 10,
            "learning_rate": 0.0001,                    
            "d_ff": 2048, 
            "e_layers": 2, 
            "d_layers": 1,   
            "factor": 1, 
            "n_heads": 8,
            "d_model": 512,
            "dropout": 0.5,
            "activation": "gelu",
            "embed": "timeF",
            "down_sampling_layers": 0, # need to change when the ts length is small
            "down_sampling_window": 1,
            "batch_size": 32,
            "down_sampling_method": "None",
            "top_k": 5,
            "num_kernels": 6,
            "channel_independence": 1,
            "decomp_method": "moving_avg",
            "moving_avg": 25,
            "patience": 3,
            "use_norm": 1

        }, model_config)

        if self.seq_len <= 10:
            self.model_config["down_sampling_layers"] = 1
            
        self.dataset_config = dataset_config
        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.SegRNN import Model

        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)
        self.freq = self.dataset_config.setdefault("frequency", 't')
        seg_len = self.model_config.setdefault("seg_len", 24)
        
        # check seg length
        if self.seq_len % seg_len == 0 and self.pred_len % seg_len == 0:
            self.seg_len = seg_len
        else:
            self.seg_len = max(int(math.gcd(self.seq_len, self.pred_len)), 1)
            logger.debug(f"Found seg_len={self.seg_len} to replace original number {seg_len}, according to the greatest common divisor given seq_len={self.seq_len} and pred_len={self.pred_len}")

        configs = SimpleNamespace(
            task_name=self.model_config['task_name'],
            seq_len=self.seq_len,
            seg_len=self.seg_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            patch_len=self.patch_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            c_out=self.num_features,
            d_model=self.model_config["d_model"],
            d_ff=self.model_config["d_ff"],
            e_layers=self.model_config["e_layers"],
            d_layers=self.model_config["d_layers"],
            factor=self.model_config["factor"],
            n_heads=self.model_config["n_heads"],
            dropout=self.model_config["dropout"],
            embed=self.model_config["embed"],
            freq=self.dataset_config["frequency"],
            top_k=self.model_config["top_k"],
            num_kernels=self.model_config["num_kernels"],
            activation=self.model_config["activation"],
            down_sampling_layers=self.model_config["down_sampling_layers"],
            down_sampling_window=self.model_config["down_sampling_window"],
            channel_independence=self.model_config["channel_independence"],
            decomp_method=self.model_config["decomp_method"],
            moving_avg=self.model_config["moving_avg"],
            use_norm=self.model_config["use_norm"],
            down_sampling_method=self.model_config["down_sampling_method"]
        )
        
        model = Model(configs).to(self.device)
        

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    