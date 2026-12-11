# -*- coding: utf-8 -*-
"""
Created on Sat Oct 26 12:33:38 2024
code adapt from darts naive integrations to support numpy series (UTS and MTS): https://unit8co.github.io/darts/_modules/darts/models/forecasting/baselines.html#NaiveMean
Modified by the benchmark authors.
"""

import numpy as np 
import pandas as pd

class NaiveMean:
    def __init__(self):
        self.mean_val = None

    def fit(self, series):

        # check series shape
        if series.ndim == 1:
            self.mean_val = np.mean(series)
        elif series.ndim == 2:
            ts_len, n_channels = series.shape
            self.mean_val = np.mean(series, axis=0, keepdims=True) # keep mean for each channel
        else:
            raise ValueError(f"Series must be 1D or 2D. Found shape of {series.shape}")
        return self

    def predict(self, H):
        if np.isscalar(self.mean_val):  # Univariate case
            forecast = np.full(H, self.mean_val)  # 1D array
        else:  # Multivariate case
            forecast = np.tile(self.mean_val, (H, 1)) # copy acrss H time steps

        return forecast
    
class NaiveSeasonal:
    def __init__(self, K=1):
        self.K = K
        self.last_k_vals = None

    def fit(self, series):
        
        # check data shape
        if series.ndim == 1:
            self.n_channels = 1 # shape of (num_step, )
        elif series.ndim == 2:
            self.n_channels = series.shape[1] # shape of (num_step, n_channels)
        elif series.ndim != 1 and series.ndim != 2:
            raise ValueError(f"Series must be 1D or 2D. Found shape of {series.shape}")
        
        # 1D time series (num_step,) or 2D (num_step, n_channels)
        self.last_k_vals = series[-self.K:]
        return self

    def predict(self, H):

        forecast = [self.last_k_vals[i % self.K] for i in range(H)]

        # support both univariate and multivariate
        if self.n_channels == 1:
            forecast = np.concatenate([np.atleast_1d(x) for x in forecast], axis=0) # 1D array
        else:
            forecast = np.stack(forecast, axis=0) # 2D, shape of (num_step, n_channels)

        return np.array(forecast)
    
class NaiveDrift:
    def __init__(self):
        self.first = None
        self.last = None
        self.slope = None

    def fit(self, series):
        
        # check data shape
        if series.ndim != 1 and series.ndim != 2:
            raise ValueError(f"Series must be 1D or 2D. Found shape of {series.shape}")
    
        self.series = series
        self.first = series[0]
        self.last = series[-1]
        T = len(series) - 1
        self.slope = (self.last - self.first) / T
        return self

    def predict(self, H):

        n_channels = self.series.shape[-1]

        forecast = [self.last + (i + 1) * self.slope for i in range(H)]

        # support both univariate and multivariate
        if n_channels == 1:
            forecast = np.concatenate(forecast, axis=0) # 1D array
        else:
            forecast = np.stack(forecast, axis=0) # 2D, shape of (num_step, n_channels)

        return np.array(forecast)
    
class NaiveMovingAverage:
    def __init__(self, input_chunk_length=1):
        self.input_chunk_length = input_chunk_length
        self.rolling_window = None

    def fit(self, series):
        
        if series.ndim == 1:
            self.rolling_window = series[-self.input_chunk_length:]
        elif series.ndim == 2:
            self.rolling_window = series[-self.input_chunk_length:, :]
        else:
            raise ValueError(f"Series must be 1D or 2D. Found shape of {series.shape}")

        return self

    def predict(self, n):
        if self.rolling_window.ndim == 1:
            average = np.mean(self.rolling_window)
            forecast = np.full(n, average)
        else:
            average = np.mean(self.rolling_window, axis=0)
            forecast = np.tile(average, (n, 1))
        return forecast