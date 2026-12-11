"""1-D residual network for forecasting.

Bottleneck ResNet-50/101/152 applied along time: the input window (B, T, C) is treated as a
one-row image with C channels, and a linear layer on the pooled features gives all
``pred_len`` steps at once.

Reference
---------
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.
"""
import torch
import torch.nn as nn

# number of bottleneck blocks in the four stages (He et al., 2016, Table 1)
STAGES = {50: (3, 4, 6, 3), 101: (3, 4, 23, 3), 152: (3, 8, 36, 3)}
WIDTHS = (64, 128, 256, 512)
EXPANSION = 4


class BottleneckBlock(nn.Module):
    """1x1 -> 3x3 -> 1x1 convolutions with a skip connection."""

    def __init__(self, in_ch, width, stride=1):
        super().__init__()
        out_ch = width * EXPANSION
        # a projection is needed where the skip connection changes shape
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride), nn.BatchNorm2d(out_ch))
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, width, 1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=stride, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, out_ch, 1), nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        return torch.relu(self.residual(x) + self.shortcut(x))


class Model(nn.Module):
    """ResNet forecaster; ``forward`` maps (B, T, C) to (B, pred_len, C)."""

    def __init__(self, in_channels, seq_length, pred_len, num_layers=50):
        super().__init__()
        if num_layers not in STAGES:
            raise ValueError(f"num_layers must be one of {sorted(STAGES)}, got {num_layers}")
        self.n_channels, self.seq_length, self.pred_len = in_channels, seq_length, pred_len

        # stem: the 7-wide convolution and max-pooling act along time only
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, (1, 7), stride=(1, 2), padding=(0, 3), bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d((1, 3), stride=(1, 2), padding=(0, 1)),
        )
        blocks, ch = [], 64
        for stage, (width, depth) in enumerate(zip(WIDTHS, STAGES[num_layers])):
            for i in range(depth):
                blocks.append(BottleneckBlock(ch, width, stride=2 if stage > 0 and i == 0 else 1))
                ch = width * EXPANSION
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, in_channels * pred_len))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        # normalise each window and channel, undo it on the forecast
        mean = x_enc.mean(dim=1, keepdim=True).detach()
        centred = x_enc - mean
        std = torch.sqrt(centred.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        image = (centred / std).transpose(1, 2).unsqueeze(2)  # (B, C, 1, T)
        out = self.head(self.blocks(self.stem(image)))
        return out.view(len(out), self.pred_len, self.n_channels) * std + mean
