import torch
import numpy as np
import pandas as pd

from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset

from ...data.data_utils import split_time
from ...data.dataset import DeepLearningTimeSeriesDataset


from ...utils.frame import long_to_wide, wide_to_long, detect_format
from .deeplearning_base import DeepLearningForecaster

from ..base import register
import logging

logger = logging.getLogger(__name__)

@register("cyclenet", "cycle_net")
class CycleNetForecaster(DeepLearningForecaster):
    """
    CycleNet — Neural forecasting model designed to capture periodic and cyclic patterns.

    Overview:
    CycleNet models periodic structures in time series by learning cycle-aware 
    representations that enhance long-term forecasting. Its lightweight design 
    supports multiple backbone types and can optionally incorporate normalization 
    to stabilize training.

    Parameters
    ----------
    num_features : int
        Number of input features (channels) in each time series.
    seq_len : int, default=96
        Length of the input sequence.
    pred_len : int, default=96
        Forecast horizon.
    label_len : int, default=0
        Placeholder for compatibility; not explicitly used by CycleNet.
    device : str, optional
        Device identifier (e.g., "cuda" or "cpu"). If None, the forecaster selects 
        "cuda" when available, otherwise defaults to "cpu".
    model_config : dict, optional
        Configuration parameters for the CycleNet model. Supported keys include:
        - model : str  
            Model name identifier, e.g., "cyclenet".
        - model_type : str  
            Backbone type (e.g., "mlp").
        - d_model : int  
            Hidden dimension of the network.
        - use_revin : bool  
            Whether to apply RevIN normalization.
        - batch_size : int  
            Training batch size.
        - num_epochs : int  
            Number of training epochs.
        - learning_rate : float  
            Learning rate for optimization.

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
    .. [1] Lin, S., Lin, W., Hu, X., Wu, W., Mo, R., & Zhong, H. (2024). 
           "CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns." 
           Thirty-eighth Conference on Neural Information Processing Systems (NeurIPS).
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
            "model": "cycleitransformer",
            "wrapper_function_name": "run_cycle_base",
            "model_type": "mlp", 
            "d_model": 512,
            "use_revin": True,
            "batch_size": 16,
            "num_epochs": 30,
            "learning_rate": 0.0001
        }, model_config)

        self.dataset_config = dataset_config


        # calculate cycle based on frequency
        self.freq = self.dataset_config.setdefault("frequency", 't')
        self.cycle = self._calculate_seaonal_period(self.freq)
        logger.debug('%s %s', "Found seasonal period (cycle): ", self.cycle)

        
        # Initialize results storage
        self.results = None
        
        if self.verbose:
            logger.debug(f"Using device: {self.device}")

        self.model = self._initialize_model()

    def _calculate_seaonal_period(self, freq):
        
        freq_upper = freq.upper()
        
        if freq_upper in ["H", "1H"]:
            seasonal_period = 24
        elif freq_upper in ["30MIN", "30T"]:
            seasonal_period = 48
        elif freq_upper in ["15MIN", "15T", "10MIN", "10T", "5MIN", "5T", "1MIN"]:
            seasonal_period = 12 # fall back to 12 for sub-hourly data to avoid too long seasonal period 
        elif freq_upper in ["D"]:
            seasonal_period = 7
        elif freq_upper in ["W", "W-FRI", "W-SUN", "W-MON"]:
            seasonal_period = 4
        elif freq_upper in ["MS", "M"]:
            seasonal_period = 12
        elif freq_upper in ["Q", "QS"]:
            seasonal_period = 4
        elif freq_upper in ["Y", "YS", "A", "AS"]:
            seasonal_period = 1
        else:
            seasonal_period = 1

        logger.debug('%s %s %s %s', "Detected frequency: ", freq, " | Set seasonal period to: ", seasonal_period)

        return seasonal_period
    
    def _initialize_model(self):
        """Create and initialize the model instance."""

        from ...models.CycleNet import Model

        configs = SimpleNamespace(
  
            seq_len=self.seq_len,
            label_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.num_features,
            dec_in=self.num_features,
            use_revin=self.model_config.setdefault("use_revin", True),
            model_type=self.model_config.setdefault("model_type", "mlp"),
            d_model=self.model_config.setdefault("d_model", 64),
            cycle=self.cycle

        )
        
        model = Model(configs).to(self.device)
        
        self.learning_rate = self.model_config.setdefault("learning_rate", 0.001)
        self.num_epochs = self.model_config.setdefault("num_epochs", 10)
        self.batch_size = self.model_config.setdefault("batch_size", 1)
        self.patience = self.model_config.setdefault("patience", 3)

        self.scaler = None

        if self.verbose:
            logger.debug(f"Model: {model.__class__.__name__}")
            logger.debug(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        return model
    
    def _preprocess_batch(self, batch_x):
        """Add feature dimension to input if needed."""
        # If model requires a feature dimension for input
        if hasattr(self.model, 'input_size') and self.model.input_size > 0:
            if batch_x.dim() == 2:  # [batch_size, seq_length]
                batch_x = batch_x.unsqueeze(2)  # [batch_size, seq_length, input_size=1]
        return batch_x
    
    def _prepare_train_val_data(self, data_df, val_ratio=0.25):
        """prepare train validation split per series id"""


        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")


        X_list_train, y_list_train, Xm_list_train, ym_list_train, fcts_list_train, win_ids_train = [], [], [], [], [], []
        X_list_val, y_list_val, Xm_list_val, ym_list_val, fcts_list_val, win_ids_val = [], [], [], [], [], []
        cycle_index_train, cycle_index_val = [], []
        self.history_timesteps_dict = {}


        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            train_df, val_df = split_time(df_sid, 
                                          ratio=val_ratio, 
                                          seq_len=self.seq_len)
            
            if len(train_df) < self.seq_len + self.pred_len:
                raise ValueError("Not enough data for training.")
            if len(val_df) < self.seq_len + self.pred_len: 
                raise ValueError("Not enough data for validation.")
            

            train_set = DeepLearningTimeSeriesDataset(data_df=train_df,
                                                    seq_length=self.seq_len,
                                                    label_length=self.label_len, 
                                                    pred_length=self.pred_len,
                                                    norm=self.norm,
                                                    freq=self.freq)
        
            X_train, y_train, X_mark_train, y_mark_train, fcts_train, scaler = train_set.get_data()

            cycle_idx_train_sample = (np.arange(len(X_train)) + self.seq_len) % self.cycle



            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy_train", None) is not None:
                X_train = self.rolling_strategy_train.sample(X_train)
                y_train = self.rolling_strategy_train.sample(y_train)
                X_mark_train = self.rolling_strategy_train.sample(X_mark_train)
                y_mark_train = self.rolling_strategy_train.sample(y_mark_train)
                fcts_train = self.rolling_strategy_train.sample(fcts_train)
                cycle_idx_train_sample = self.rolling_strategy_train.sample(cycle_idx_train_sample)

            X_list_train.append(X_train)
            y_list_train.append(y_train)
            Xm_list_train.append(X_mark_train)
            ym_list_train.append(y_mark_train)
            fcts_list_train.append(fcts_train)
            # add cycle index for training data
            cycle_index_train.append(cycle_idx_train_sample)


            val_set = DeepLearningTimeSeriesDataset(data_df=val_df,
                                                seq_length=self.seq_len, 
                                                label_length=self.label_len,
                                                pred_length=self.pred_len,
                                                scaler=self.scaler,
                                                norm=self.norm,
                                                freq=self.freq
                                                )
        
        
        
            X_val, y_val, X_mark_val, y_mark_val, fcts_val,  _ = val_set.get_data()

            cycle_idx_val_sample = (np.arange(len(X_val)) + len(X_train) + self.seq_len) % self.cycle

            if getattr(self, "rolling_strategy_train", None) is not None:
                X_val = self.rolling_strategy_train.sample(X_val)
                y_val = self.rolling_strategy_train.sample(y_val)
                X_mark_val = self.rolling_strategy_train.sample(X_mark_val)
                y_mark_val = self.rolling_strategy_train.sample(y_mark_val)
                fcts_val = self.rolling_strategy_train.sample(fcts_val)
                cycle_idx_val_sample = self.rolling_strategy_train.sample(cycle_idx_val_sample)

            X_list_val.append(X_val)
            y_list_val.append(y_val)
            Xm_list_val.append(X_mark_val)
            ym_list_val.append(y_mark_val)
            fcts_list_val.append(fcts_val)
            # add cycle index for validation data
            cycle_index_val.append(cycle_idx_val_sample)

            # record the history timesteps for this sid (used for indexing cycle index in the future/test data)
            self.history_timesteps_dict[sid] = len(X_train) + len(X_val)

        # concatenate across sid
        self.X_train = np.concatenate(X_list_train, axis=0)
        self.y_train = np.concatenate(y_list_train, axis=0)
        self.X_mark_train = np.concatenate(Xm_list_train, axis=0)
        self.y_mark_train = np.concatenate(ym_list_train, axis=0)
        self.fcts_train = np.concatenate(fcts_list_train, axis=0)
        self.cycle_index_train = np.concatenate(cycle_index_train, axis=0)
        

        self.X_val = np.concatenate(X_list_val, axis=0)
        self.y_val = np.concatenate(y_list_val, axis=0)
        self.X_mark_val = np.concatenate(Xm_list_val, axis=0)
        self.y_mark_val = np.concatenate(ym_list_val, axis=0)
        self.fcts_val = np.concatenate(fcts_list_val, axis=0)
        self.cycle_index_val = np.concatenate(cycle_index_val, axis=0)
        
        self.scaler = scaler # BUG: fix in the future (scaler should be different across sid)


        train_dataset = TensorDataset(torch.tensor(self.X_train).float(), 
                                      torch.tensor(self.y_train).float(),
                                      torch.tensor(self.X_mark_train).float(), 
                                      torch.tensor(self.y_mark_train).float(),
                                      torch.tensor(self.cycle_index_train).long()
                                      )
        val_dataset = TensorDataset(torch.tensor(self.X_val).float(), 
                                    torch.tensor(self.y_val).float(),
                                    torch.tensor(self.X_mark_val).float(), 
                                    torch.tensor(self.y_mark_val).float(),
                                    torch.tensor(self.cycle_index_val).long()
                                    )
        
        train_loader = DataLoader(train_dataset, 
                                  batch_size=self.batch_size, 
                                  shuffle=True,
                                  drop_last=False)
        val_loader = DataLoader(val_dataset, 
                                batch_size=self.batch_size, 
                                shuffle=False,
                                drop_last=False)
        

        return train_loader, val_loader


    def _prepare_test_data_rolling(self, data_df: pd.DataFrame):
        """
        Prepare test data for multi-series long-format input:
        expects columns [id, date, cols, data] (id optional; if missing, treated as single-series).

        Builds sliding windows per id, concatenates across ids, applies optional rolling sampler,
        and returns a DataLoader. Also stores per-window metadata:
        - self.fcts_test        : np.ndarray shape (N_total,)
        - self.window_ids_test  : list[str] or np.ndarray of ids per window (len N_total)
        """
        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")


        X_list, y_list, Xm_list, ym_list, fcts_list, win_ids = [], [], [], [], [], []
        cycle_index_test = []

        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # generate sequence (sliding window w/ stride=1)
            test_set = DeepLearningTimeSeriesDataset(
                data_df=df_sid,
                seq_length=self.seq_len,
                label_length=self.label_len,
                pred_length=self.pred_len,
                scaler=self.scaler,                  # if you normalized beforehand, pass per-id scaler as needed
                sampling="none",                     # sampling is handled by rolling_strategy below
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
                freq=self.freq,
            )
            X_i, y_i, Xm_i, ym_i, fcts_i, _ = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self.feat_col_name = test_set.get_feature_col_name()

            # calculate the cycle index based on the history timesteps if any
            cycle_index_test_i = None
            if sid in self.history_timesteps_dict:
                cycle_index_test_i = (np.arange(len(X_i)) + self.history_timesteps_dict[sid] + self.seq_len) % self.cycle
            else:
                cycle_index_test_i = (np.arange(len(X_i)) + self.seq_len) % self.cycle
            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            # Apply rolling sampler for each series (if provided)
            if getattr(self, "rolling_strategy", None) is not None:
                X_i = self.rolling_strategy.sample(X_i)
                y_i = self.rolling_strategy.sample(y_i)
                Xm_i = self.rolling_strategy.sample(Xm_i)
                ym_i = self.rolling_strategy.sample(ym_i)
                fcts_i = self.rolling_strategy.sample(fcts_i)
                cycle_index_test_i = self.rolling_strategy.sample(cycle_index_test_i)

            X_list.append(X_i)
            y_list.append(y_i)
            Xm_list.append(Xm_i)
            ym_list.append(ym_i)
            fcts_list.append(fcts_i)
            win_ids.extend([sid] * len(X_i))
            cycle_index_test.append(cycle_index_test_i)

        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.X_mark_test = np.concatenate(Xm_list, axis=0)
        self.y_mark_test = np.concatenate(ym_list, axis=0)
        self.fcts_test = np.concatenate(fcts_list, axis=0)
        self.window_ids_test = np.array(win_ids)
        self.cycle_index_test = np.concatenate(cycle_index_test, axis=0)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
            torch.tensor(self.X_mark_test).float(),
            torch.tensor(self.y_mark_test).float(),
            torch.tensor(self.cycle_index_test).long()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        return test_loader
    
    
    def _prepare_future_date(self, df_sid, pred_len):
        """Fetch the future date give dataframe from each sid."""

        date_sid = pd.to_datetime(df_sid['date'].drop_duplicates())

        last_date = date_sid.max()
        freq = pd.infer_freq(date_sid)

        if freq is None:
            raise ValueError("Cannot infer frequency from date_sid. Please provide one explicitly.")

        future_dates = pd.date_range(
            start=last_date + pd.tseries.frequencies.to_offset(freq),
            periods=pred_len,
            freq=freq
        ).to_list()

        return future_dates


    def _prepare_test_data(self, data_df: pd.DataFrame):
        """
        Prepare test data for multi-series long-format input (no rolling):
        expects columns [id, date, cols, data] (id optional; if missing, treated as single-series).

        Builds sliding windows per id, concatenates across ids,
        and returns a DataLoader. Also stores per-window metadata:
        - self.fcts_test        : np.ndarray shape (N_total,)
        - self.window_ids_test  : list[str] or np.ndarray of ids per window (len N_total)
        """
        id_col = getattr(self, "id_col", "id")
        has_id = id_col in data_df.columns
        ids = data_df[id_col].unique().tolist() if has_id else ["__single__"]

        if detect_format(data_df) == "wide":
            data_df = wide_to_long(data_df)
            logger.debug("Transform wide table to long table.")

        X_list, y_list, Xm_list, ym_list, fcts_list, win_ids = [], [], [], [], [], []
        future_dfs = []
        cycle_index_test = []
        
        # Build per-id datasets and collect
        for sid in ids:
            df_sid = data_df if not has_id else data_df[data_df[id_col] == sid]

            # get the future date df (dummy)
            future_dates = self._prepare_future_date(df_sid, self.pred_len)

            # datasets pivot channels into sorted columns, so predictions come out in sorted
            # channel order; the future frame must use the same order.
            col_order = sorted(df_sid["cols"].drop_duplicates().tolist())

            future_df_sid = pd.DataFrame({
                "id":   df_sid["id"].iloc[0],
                "date": np.repeat(future_dates, len(col_order)),
                "cols": np.tile(col_order, len(future_dates)),
                "data": np.nan,
            })
            future_dfs.append(future_df_sid)

            # append and sort (id, date, cols)
            df_sid_ext = (
                pd.concat([df_sid, future_df_sid], ignore_index=True)
                .sort_values(["id", "date", "cols"], kind="stable")
                .reset_index(drop=True)
            )

            # generate sequence (sliding window w/ stride=1)
            test_set = DeepLearningTimeSeriesDataset(
                data_df=df_sid_ext,
                seq_length=self.seq_len,
                label_length=self.label_len,
                pred_length=self.pred_len,
                scaler=self.scaler,                  
                sampling="none",                 
                sampling_rate=1.0,
                norm=getattr(self, "norm", False),
                random_state=self.random_state,
                freq=self.freq,
            )
            X_i, y_i, Xm_i, ym_i, fcts_i, _ = test_set.get_data()  # fcts_i aligns 1:1 with windows for this id
            self.feat_col_name = test_set.get_feature_col_name()

            if X_i is None or len(X_i) == 0:
                raise ValueError(f"Test data sequences are not generated properly given id={sid}.")
            
            if len(X_i[-1]) < self.seq_len:
                raise ValueError(f"Test data sequences are not long enough ({len(X_i[-1])}) compared with seq_len={self.seq_len}.")

            # non-rolling, fetch the last window
            X_list.append([X_i[-1]])
            y_list.append([y_i[-1]])
            Xm_list.append([Xm_i[-1]])
            ym_list.append([ym_i[-1]])
            fcts_list.append([fcts_i[-1]])
            win_ids.extend([sid])
            if sid in self.history_timesteps_dict:
                cycle_index_test.append([(self.history_timesteps_dict[sid] + self.seq_len) % self.cycle])
            else:
                cycle_index_test.append([(self.seq_len + 1) % self.cycle])

            
        if not X_list:
            raise ValueError("No test windows could be created from the provided dataframe.")

        # Concatenate across ids
        self.X_test = np.concatenate(X_list, axis=0)
        self.y_test = np.concatenate(y_list, axis=0)
        self.X_mark_test = np.concatenate(Xm_list, axis=0)
        self.y_mark_test = np.concatenate(ym_list, axis=0)
        self.fcts_test = np.array(fcts_list)
        self.window_ids_test = np.array(win_ids)
        self.cycle_index_test = np.array(cycle_index_test)
        
        # concatenate all future dfs
        self.future_df_all = pd.concat(future_dfs, ignore_index=True)

        # Torch dataset/loader
        test_dataset = TensorDataset(
            torch.tensor(self.X_test).float(),
            torch.tensor(self.y_test).float(),
            torch.tensor(self.X_mark_test).float(),
            torch.tensor(self.y_mark_test).float(),
            torch.tensor(self.cycle_index_test).long()
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
        )

        return test_loader


    def _forward_batch(self, model, batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle_index):
        """CycleNet also takes the cycle index of each window (the 5th tensor of its loaders);
        training, validation and prediction loops (and the quantile head) come from the base class."""
        dec_inp = self._decoder_input(batch_y)
        outputs = model(batch_x, batch_cycle_index.to(self.device), batch_x_mark, dec_inp, batch_y_mark)
        if isinstance(outputs, tuple):
            return outputs
        return outputs[:, -self.pred_len:, :]
