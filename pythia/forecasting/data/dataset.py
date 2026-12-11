import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from .timefeatures import time_features
import logging

logger = logging.getLogger(__name__)


# import sys
# from utils import split_time

# from data.timefeatures import time_features

class TimeSeriesDataset:
    def __init__(self, 
                 data_df,
                 seq_length=24, 
                 pred_length=12, 
                 scaler=None,
                 scaler_type='standard',
                 sampling="none",
                 sampling_rate=1.0,
                 norm=True,
                 random_state=42):
        
        self.data = data_df
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.random_state = random_state
        self.scaler = scaler
        self.scaler_type = scaler_type.lower()

        self.sampling = sampling.lower()
        self.sampling_rate = sampling_rate
    
        self.norm = norm

        # Process data
        self._read_data()
        self._normalize_data()
        self._create_sequences()
    
    def _initialize_scalers(self):
        """Initialize scalers based on the specified scaler type."""
        if self.scaler_type == 'minmax':
            from sklearn.preprocessing import MinMaxScaler
            self.scaler = MinMaxScaler()
        elif self.scaler_type == 'standard':
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
        elif self.scaler_type == 'robust':
            from sklearn.preprocessing import RobustScaler
            self.scaler = RobustScaler()
        elif self.scaler_type == 'none' or self.scaler_type == 'false':
            self.scaler = None
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}. Choose from 'minmax', 'standard', 'robust', or 'none'")
    
    def _read_data(self):
        """Read and preprocess the raw data for both univariate and multivariate cases"""
        
        if 'data' in self.data.columns and 'cols' in self.data.columns:
            self.data.loc[:, 'data'] = self.data['data'].apply(pd.to_numeric, errors='coerce')
            
            if 'date' in self.data.columns:
                self.data.loc[:, 'date'] = pd.to_datetime(self.data['date'])
                
            # Determine if univariate or multivariate based on unique values in 'cols'
            num_features = len(self.data['cols'].unique())
            self.is_univariate = (num_features == 1)

            self.time_stamp = self.data['date'].drop_duplicates().tolist()
            
            # Pivot the data
            self.data = self.data.pivot(index='date', columns='cols', values='data')
            self.data = self.data.sort_index()
            
            self.data = self.data.dropna(axis=1, how='all')
        else:
            # If the data is already in the correct format
            # Assume it's indexed by date already
            self.is_univariate = (self.data.shape[1] == 1)
            self.data = self.data.sort_index()
            self.time_stamp = self.data.index.tolist()
    
        self.data.ffill(inplace=True)
        self.data.bfill(inplace=True)

        self.feat_col_name = self.data.columns.tolist()


    def _normalize_data(self):
        """Normalize data with specified scalar"""
        
        if self.norm:
            if self.scaler:

                self.data_scaled = self.scaler.transform(self.data.values)

            elif self.scaler is None and self.scaler_type not in ['none', 'false']:

                self._initialize_scalers()
                self.data_scaled = self.scaler.fit_transform(self.data.values)

            else:
                self.data_scaled = self.data.values.copy()
        else:
            self.data_scaled = self.data.values.copy()

        
    def _create_sequences(self):
        """Create sliding windows for each split"""
        seq_x, seq_y, fcts = self._create_sequence_data(self.data_scaled, self.time_stamp)

        self.seq_x, self.seq_y, self.fcts = self._sample_data(seq_x, seq_y, fcts)

    def _sample_data(self, seq_x, seq_y, fcts):

        if self.sampling == 'none':

            return seq_x, seq_y, fcts
        
        elif self.sampling == 'even':

            total_num = len(seq_x)
            stride = int(1/self.sampling_rate)

            return seq_x[::stride], seq_y[::stride], fcts[::stride]
        
        elif self.sampling == 'random':

            total_num = len(seq_x)
            sampling_num = int(total_num * self.sampling_rate)

            rng = np.random.default_rng(seed=self.random_state)  # Create a local random generator
            indices = rng.choice(total_num, size=sampling_num, replace=False)

            return seq_x[indices, :], seq_y[indices, :], fcts[indices, :]
        
        else:
            raise ValueError(f"{self.sampling} is not supported. Choose from ['none', 'even', 'random']")
        
        
    def _create_sequence_data(self, data, time_stamp):
        """Helper method to create sequences from data"""
        X, y, fcts = [], [], []
        for i in range(len(data) - self.seq_length - self.pred_length + 1):
            X.append(data[i:i+self.seq_length])
            y.append(data[i+self.seq_length:i+self.seq_length+self.pred_length])
            fcts.append(time_stamp[i+self.seq_length-1])
        
        return np.array(X), np.array(y), np.array(fcts)
    
    def get_data(self):
        """Return all processed data"""
        return  (self.seq_x, 
                 self.seq_y,
                 self.fcts,
                 self.scaler)
    
    def get_scalers(self):
        """Return all scalers"""
        return self.scaler
    
    def get_feature_col_name(self):
        return self.feat_col_name
    
    def __getitem__(self, index):
        return (
            self.seq_x[index],        # x_enc
            self.seq_y[index],        # y (future values)
            self.fcts[index]          # fct
        )
    

class StatisticalTimeSeriesDataset:
    def __init__(self, 
                 data_df,
                 seq_length=24, 
                 pred_length=12,
                 rolling_start_index=0, 
                 scaler=None,
                 scaler_type='standard',
                 sampling="none",
                 norm=True,
                 sampling_rate=1.0,
                 max_seq_len = 2048,
                 random_state=42):
        
        self.data = data_df
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.rolling_start_index = rolling_start_index
        self.random_state = random_state
        self.scaler = scaler
        self.scaler_type = scaler_type.lower()
        self.norm = norm

        self.sampling = sampling.lower()
        self.sampling_rate = sampling_rate

        self.max_seq_len = max_seq_len
    
        
        # Process data
        self._read_data()
        self._normalize_data()
        self._create_sequences()
    
    def _initialize_scalers(self):
        """Initialize scalers based on the specified scaler type."""
        if self.scaler_type == 'minmax':
            from sklearn.preprocessing import MinMaxScaler
            self.scaler = MinMaxScaler()
        elif self.scaler_type == 'standard':
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
        elif self.scaler_type == 'robust':
            from sklearn.preprocessing import RobustScaler
            self.scaler = RobustScaler()
        elif self.scaler_type == 'none' or self.scaler_type == 'false':
            self.scaler = None
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}. Choose from 'minmax', 'standard', 'robust', or 'none'")
    
    def _read_data(self):
        """Read and preprocess the raw data for both univariate and multivariate cases"""
        
        if 'data' in self.data.columns and 'cols' in self.data.columns:
            self.data.loc[:, 'data'] = self.data['data'].apply(pd.to_numeric, errors='coerce')
            
            if 'date' in self.data.columns:
                self.data.loc[:, 'date'] = pd.to_datetime(self.data['date'])
                
            # Determine if univariate or multivariate based on unique values in 'cols'
            num_features = len(self.data['cols'].unique())
            self.is_univariate = (num_features == 1)
            
            self.time_stamp = self.data['date'].drop_duplicates().tolist()

            # Pivot the data
            data_pivot = self.data.pivot(index='date', columns='cols', values='data')
            data_pivot = data_pivot.sort_index()
            df_reset = data_pivot.reset_index()
            self.data = data_pivot
            
            self.data = self.data.dropna(axis=1, how='all')
        else:
            # If the data is already in the correct format
            # Assume it's indexed by date already
            self.is_univariate = (self.data.shape[1] == 1)
            self.data = self.data.sort_index()
            self.time_stamp = self.data.index.tolist()
    
        self.data.ffill(inplace=True)
        self.data.bfill(inplace=True)

        self.feat_col_name = self.data.columns.tolist()

    def _normalize_data(self):
        """Normalize data with specified scalar"""
        
        if self.norm:
            if self.scaler:

                self.data_scaled = self.scaler.transform(self.data.values)

            elif self.scaler is None and self.scaler_type not in ['none', 'false']:

                self._initialize_scalers()
                self.data_scaled = self.scaler.fit_transform(self.data.values)

            else:
                self.data_scaled = self.data.values.copy()
        else:

            self.data_scaled = self.data.values.copy()

    def _create_sequences(self):
        """Create sliding windows for each split"""
        seq_x, seq_y, fcts = self._create_sequence_data(self.data_scaled, self.time_stamp)

        self.seq_x, self.seq_y, self.fcts = self._sample_data(seq_x, seq_y, fcts)

    def _sample_data(self, seq_x, seq_y, fcts):

        if self.sampling == 'none':

            return seq_x, seq_y, fcts
        
        elif self.sampling == 'even':

            total_num = len(seq_x)
            stride = int(1/self.sampling_rate)

            return seq_x[::stride], seq_y[::stride], fcts[::stride]
        
        elif self.sampling == 'random':

            total_num = len(seq_x)
            sampling_num = int(total_num * self.sampling_rate)

            rng = np.random.default_rng(seed=self.random_state)  # Create a local random generator
            indices = rng.choice(total_num, size=sampling_num, replace=False)

            return seq_x[indices], seq_y[indices], fcts[indices, :]
        
        
    def _create_sequence_data(self, data, time_stamp):
        """Helper method to create sequences from data"""
        X, y, fcts = [], [], []
        n = len(data)
        max_seq_len = self.max_seq_len

        for i in range(len(data) - self.pred_length + 1):
            
            if i < self.rolling_start_index:
                continue
            
            # For each prediction point, we include all historical data up to that point, but limit it to max_seq_len if specified (for memory efficiency)
            start = 0 if max_seq_len is None else max(0, i - max_seq_len)
            
            X.append(data[start:i].astype(np.float32, copy=True))
            y.append(data[i:i+self.pred_length].astype(np.float32, copy=True))
            fcts.append(time_stamp[start:i]) # include all previous timestamp until the max_seq_len limit (if applicable)

        
        return np.array(X, dtype=object), np.array(y), np.array(fcts, dtype=object)
    
    def get_data(self):
        """Return all processed data"""
        return  (self.seq_x, 
                 self.seq_y,
                 self.fcts,
                 self.scaler)

    def __getitem__(self, index):
        return (
            self.seq_x[index],        # x_enc
            self.seq_y[index],        # y (future values)
            self.fcts[index],         # fct
        )
    
    def get_scalers(self):
        """Return all scalers"""
        return self.scaler

    def get_feature_col_name(self):
        return self.feat_col_name
    


class DeepLearningTimeSeriesDataset(TimeSeriesDataset):

    # Adapted from: https://github.com/thuml/Time-Series-Library/blob/main/data_provider/data_loader.py

    def __init__(self, 
                 data_df,
                 seq_length=24, 
                 label_length=0,
                 pred_length=12, 
                 scaler=None,
                 scaler_type='standard',
                 sampling="none",
                 sampling_rate=1.0,
                 random_state=42,
                 timeenc=1,
                 norm=True,
                 freq='t'):

        self.data = data_df
        self.seq_length = seq_length
        self.label_length = label_length
        self.pred_length = pred_length
        self.random_state = random_state
        self.scaler = scaler
        self.scaler_type = scaler_type.lower()
        self.norm = norm

        self.sampling = sampling.lower()
        self.sampling_rate = sampling_rate
        self.timeenc = timeenc
        self.freq = freq
    
        # Process data
        self._read_data()
        self._normalize_data()
        self._create_sequences()
    
        
    def _read_data(self):
        """Read and preprocess the raw data"""
        
        if 'data' in self.data.columns and 'cols' in self.data.columns:
            self.data.loc[:, 'data'] = self.data['data'].apply(pd.to_numeric, errors='coerce')
            
            if 'date' in self.data.columns:
                # self.data['date'] = pd.to_datetime(self.data['date'])
                self.data.loc[:, 'date'] = pd.to_datetime(self.data['date'])
                
            # Determine if univariate or multivariate based on unique values in 'cols'
            num_features = len(self.data['cols'].unique())
            self.is_univariate = (num_features == 1)
            
            self.time_stamp = self.data['date'].drop_duplicates().tolist()

            # Pivot the data
            data_pivot = self.data.pivot(index='date', columns='cols', values='data')
            data_pivot = data_pivot.sort_index()
            df_reset = data_pivot.reset_index()
            self.data = data_pivot
            
            self.data = self.data.dropna(axis=1, how='all')
        else:
            # If the data is already in the correct format
            # Assume it's indexed by date already
            self.is_univariate = (self.data.shape[1] == 1)
            self.data = self.data.sort_index()
            self.time_stamp = self.data.index.tolist()
    
        self.data.ffill(inplace=True)
        self.data.bfill(inplace=True)

        self.feat_col_name = self.data.columns.tolist()

        # load time stamp for calculating time features
        df_stamp = df_reset[['date']]
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)

            if data_stamp is None or data_stamp.shape[0] == 0:
                # fallback to a dummy feature (e.g., zero vector)
                data_stamp = np.zeros((1, len(self.data)))
            data_stamp = data_stamp.transpose(1, 0)

        self.data_stamp = data_stamp
        # print(f"[DEBUG] {self.data_stamp.shape=}, {self.data.shape=}")
        assert len(self.data_stamp) == len(self.data)
    
    def _normalize_data(self):
        """Normalize data with specified scalar"""
        
        if self.norm:
            if self.scaler:

                self.data_scaled = self.scaler.transform(self.data.values)

            elif self.scaler is None and self.scaler_type not in ['none', 'false']:

                self._initialize_scalers()
                self.data_scaled = self.scaler.fit_transform(self.data.values)

            else:
                self.data_scaled = self.data.values.copy()
        else:
            self.data_scaled = self.data.values.copy()

        
    def _create_sequences(self):
        """Create sliding windows for each split"""
        seq_x, seq_y, seq_x_mark, seq_y_mark, fcts = self._create_sequence_data(self.data_scaled, self.time_stamp, self.data_stamp)

        # print("all shape: ", seq_x.shape, seq_y.shape, seq_x_mark.shape, seq_y_mark.shape)
        self.seq_x, self.seq_y, self.seq_x_mark, self.seq_y_mark, self.fcts = self._sample_data(seq_x, 
                                                                                                seq_y, 
                                                                                                seq_x_mark, 
                                                                                                seq_y_mark,
                                                                                                fcts)

    def _sample_data(self, seq_x, seq_y, seq_x_mark, seq_y_mark, fcts):

        if self.sampling == 'none':

            return seq_x, seq_y, seq_x_mark, seq_y_mark, fcts
        
        elif self.sampling == 'even':

            total_num = len(seq_x)
            stride = int(1/self.sampling_rate)

            return seq_x[::stride], seq_y[::stride], seq_x_mark[::stride], seq_y_mark[::stride], fcts[::stride]
        
        elif self.sampling == 'random':

            total_num = len(seq_x)
            sampling_num = int(total_num * self.sampling_rate)

            rng = np.random.default_rng(seed=self.random_state)  # Create a local random generator
            indices = rng.choice(total_num, size=sampling_num, replace=False)

            return seq_x[indices, :], seq_y[indices, :], seq_x_mark[indices, :], seq_y_mark[indices, :], fcts[indices, :]
        
        else:
            raise ValueError(f"{self.sampling} is not supported. Choose from ['none', 'even', 'random']")
        
    def _create_sequence_data(self, data, time_stamp, time_feature):
        """Helper method to create sequences from data"""
        X, y, X_mark, y_mark, fcts = [], [], [], [], []

        for i in range(len(data) - self.seq_length - self.pred_length + 1):
            X.append(data[i:i+self.seq_length])
            y.append(data[i+self.seq_length-self.label_length:i+self.seq_length+self.pred_length])
            X_mark.append(time_feature[i:i+self.seq_length])
            y_mark.append(time_feature[i+self.seq_length-self.label_length:i+self.seq_length+self.pred_length])
            fcts.append(time_stamp[i+self.seq_length-1])

        return np.array(X), np.array(y), np.array(X_mark).astype(np.float64), np.array(y_mark).astype(np.float64), np.array(fcts)
    
    def get_data(self):
        """Return all processed data"""
        return  (self.seq_x, 
                 self.seq_y,
                 self.seq_x_mark,
                 self.seq_y_mark,
                 self.fcts,
                 self.scaler)
    
    def get_scalers(self):
        """Return all scalers"""
        return self.scaler

    def __len__(self):
        return len(self.seq_x)

    def __getitem__(self, index):
        return (
            self.seq_x[index],        # x_enc
            self.seq_y[index],        # y (future values)
            self.seq_x_mark[index],   # x_mark_enc
            self.seq_y_mark[index],   # x_mark_dec
            self.fcts[index]          # fct
        )

class AutoGluonTimeSeriesDataset:
    def __init__(self, 
                 data_df,
                 seq_length=24, 
                 pred_length=12, 
                 rolling_start_index=0,
                 scaler=None,
                 scaler_type='standard',
                 sampling="none",
                 sampling_rate=1.0,
                 random_state=42,
                 freq='D'):
        
        self.data = data_df
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.rolling_start_index = rolling_start_index
        self.random_state = random_state
        self.scaler = scaler
        self.scaler_type = scaler_type.lower()
        self.sampling = sampling.lower()
        self.sampling_rate = sampling_rate
        self.freq = freq
        
        self._read_data()
        self._normalize_data()
        self._create_rolling_sequences()
    
    def _initialize_scalers(self):
        if self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'robust':
            self.scaler = RobustScaler()
        elif self.scaler_type == 'none' or self.scaler_type == 'false':
            self.scaler = None
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}")
    
    def _read_data(self):
        if 'data' in self.data.columns and 'cols' in self.data.columns:
            self.data.loc[:, 'data'] = self.data['data'].apply(pd.to_numeric, errors='coerce')
            
            if 'date' in self.data.columns:
                self.data.loc[:, 'date'] = pd.to_datetime(self.data['date'])
                
            num_features = len(self.data['cols'].unique())
            self.is_univariate = (num_features == 1)
            
            self.data = self.data.pivot(index='date', columns='cols', values='data')
            self.data = self.data.sort_index()
            self.data = self.data.dropna(axis=1, how='all')
        else:
            self.is_univariate = (self.data.shape[1] == 1)
            self.data = self.data.sort_index()
    
        self.data.ffill(inplace=True)
        self.data.bfill(inplace=True)

    def _normalize_data(self):
        if self.scaler:
            self.data_scaled = self.scaler.transform(self.data.values)
        elif self.scaler is None and self.scaler_type not in ['none', 'false']:
            self._initialize_scalers()
            self.data_scaled = self.scaler.fit_transform(self.data.values)
        else:
            self.data_scaled = self.data.values.copy()

    def _create_rolling_sequences(self):
        self.rolling_data = []
        
        for i in range(len(self.data) - self.pred_length + 1):
            if i < self.rolling_start_index:
                continue
            
            historical_data = self.data_scaled[:i] if i > 0 else self.data_scaled[:1]
            future_data = self.data_scaled[i:i+self.pred_length]
            
            self.rolling_data.append({
                'historical': historical_data,
                'future': future_data,
                'split_index': i,
                'timestamps': self.data.index[i:i+self.pred_length]
            })
        
        if self.sampling != 'none':
            self.rolling_data = self._sample_rolling_data(self.rolling_data)

    def _sample_rolling_data(self, rolling_data):
        if self.sampling == 'even':
            stride = int(1/self.sampling_rate)
            return rolling_data[::stride]
        
        elif self.sampling == 'random':
            total_num = len(rolling_data)
            sampling_num = int(total_num * self.sampling_rate)
            rng = np.random.default_rng(seed=self.random_state)
            indices = rng.choice(total_num, size=sampling_num, replace=False)
            return [rolling_data[i] for i in sorted(indices)]
        
        return rolling_data
    
    def get_data(self):
        seq_x = [item['historical'] for item in self.rolling_data]
        seq_y = np.array([item['future'] for item in self.rolling_data])
        
        return (seq_x, seq_y, self.scaler)
    
    def get_ground_truth(self, sequence_idx):
        if sequence_idx >= len(self.rolling_data):
            raise IndexError(f"Sequence index {sequence_idx} out of range")
        
        return self.rolling_data[sequence_idx]['future']
    
    def get_future_timestamps(self, sequence_idx):
        if sequence_idx >= len(self.rolling_data):
            raise IndexError(f"Sequence index {sequence_idx} out of range")
        
        return self.rolling_data[sequence_idx]['timestamps']
    
    def get_num_rolling_windows(self):
        return len(self.rolling_data)
    
    def get_scalers(self):
        return self.scaler
