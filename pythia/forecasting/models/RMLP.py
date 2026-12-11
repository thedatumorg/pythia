# Adapted from https://github.com/ACAT-SCUT/CycleNet (Apache License 2.0).
# Modified by the pythia authors.
# code from: https://github.com/ACAT-SCUT/CycleNet/blob/main/models/RMLP.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.MLP = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.pred_len)
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # x: [Batch, Input length, Channel]
        seq_mean = torch.mean(x_enc, dim=1, keepdim=True)
        seq_var = torch.var(x_enc, dim=1, keepdim=True) + 1e-5
        x_enc = (x_enc - seq_mean) / torch.sqrt(seq_var)

        y = self.MLP(x_enc.permute(0,2,1)).permute(0,2,1)

        y = y * torch.sqrt(seq_var) + seq_mean
        return y # [Batch, Output length, Channel]