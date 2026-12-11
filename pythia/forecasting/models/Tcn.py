# modified code from https://github.com/locuslab/TCN with MIT License

import torch.nn as nn
# from torch.nn.utils import weight_norm
from torch.nn.utils.parametrizations import weight_norm
from torch import optim
import torch
import numpy as np

class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        # self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
        #                                    stride=stride, padding=padding, dilation=dilation))
        

        # self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
        #                                    stride=stride, padding=padding, dilation=dilation))
        
        # update the weight norm with the new API for PyTorch 2.0 and above
        conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )

        self.conv1 = weight_norm(conv1)
        self.conv2 = weight_norm(conv2)

        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TCNNetwork(nn.Module):
    def __init__(self, input_size, output_size, num_filters, num_layers, kernel_size, dropout, horizon_size):
        super(TCNNetwork, self).__init__()

        num_channels = [num_filters] * num_layers
        self.tcn = TemporalConvNet(input_size, num_channels, kernel_size=kernel_size, dropout=dropout)
        self.conv = nn.Conv1d(num_channels[-1], output_size, 1)
        self.horizon_size = horizon_size

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):

        # RevIN
        mean = x_enc.mean(dim=1, keepdim=True)
        std = x_enc.std(dim=1, keepdim=True) + 1e-6

        x_enc = (x_enc - mean) / std

        # x_enc: [B, T, C] → [B, C, T]
        x = x_enc.permute(0, 2, 1)
        y1 = self.tcn(x)  # [B, C, T]
        y_out = self.conv(y1[:, :, -self.horizon_size:])  # [B, output_size, H]
        y_out = y_out.permute(0, 2, 1).contiguous()  # → [B, H, output_size]

        # Inverse RevIN
        y_out = y_out * std + mean
        return y_out
