# Adapted from https://github.com/lss-1138/SparseTSF (Apache License 2.0).
# Modified by the pythia authors.
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.Embed import PositionalEmbedding  # Unused here, but kept if needed

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # Model parameters
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.d_model = configs.d_model
        self.model_type = configs.model_type

        assert self.model_type in ['linear', 'mlp']

        # ceil ensures we can cover the whole sequence, even if not divisible
        self.seg_num_x = (self.seq_len + self.period_len - 1) // self.period_len
        self.seg_num_y = (self.pred_len + self.period_len - 1) // self.period_len

        self.conv1d = nn.Conv1d(
            in_channels=1, out_channels=1,
            kernel_size=1 + 2 * (self.period_len // 2),
            stride=1, padding=self.period_len // 2,
            padding_mode="zeros", bias=False
        )

        if self.model_type == 'linear':
            self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.seg_num_x, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.seg_num_y)
            )

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        # x: [B, S, C]
        B, S, C = x.shape
        seq_mean = x.mean(dim=1, keepdim=True)
        x = (x - seq_mean).permute(0, 2, 1)  # [B, C, S]

        # Pad input if needed
        total_len = self.seg_num_x * self.period_len
        if x.shape[2] < total_len:
            pad_len = total_len - x.shape[2]
            x = F.pad(x, (0, pad_len))
        elif x.shape[2] > total_len:
            x = x[:, :, :total_len]  # truncate

        # Local convolution
        x_conv = self.conv1d(x.reshape(B * C, 1, total_len)).reshape(B, C, total_len)
        x = x + x_conv  # residual

        # Downsample: [B, C, total_len] → [B*C, seg_num_x, period_len] → [B*C, period_len, seg_num_x]
        x = x.reshape(B * C, self.seg_num_x, self.period_len).permute(0, 2, 1)

        # Sparse forecasting
        if self.model_type == 'linear':
            y = self.linear(x)  # [B*C, period_len, seg_num_y]
        else:
            y = self.mlp(x)

        # Upsample: [B*C, seg_num_y, period_len] → [B*C, seg_num_y * period_len]
        y = y.permute(0, 2, 1).reshape(B, C, -1)

        # Crop or pad to pred_len
        if y.shape[2] < self.pred_len:
            y = F.pad(y, (0, self.pred_len - y.shape[2]))
        elif y.shape[2] > self.pred_len:
            y = y[:, :, :self.pred_len]

        # [B, C, pred_len] → [B, pred_len, C] and de-normalize
        y = y.permute(0, 2, 1) + seq_mean

        return y