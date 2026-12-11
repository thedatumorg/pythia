"""Model-agnostic quantile head for the deep-learning forecasters.

Any backbone that maps an input window (B, seq_len, C) to a point forecast (B, pred_len, C)
gets quantile forecasts from :class:`QuantileForecastModel`: a small MLP, shared across
channels, reads each channel's input window together with its point forecast and returns
monotone offsets around the point forecast for every horizon step and quantile level.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantileHead(nn.Module):
    """Per-channel MLP: [x_c (seq_len), point_c (pred_len)] -> pred_len x Q quantiles.

    Inputs are standardised per sample and channel with the mean / std of the input window, so
    the head sees scale-free shapes and its offsets are rescaled back (wider intervals for more
    volatile windows). Quantiles cannot cross: the lowest offset is free and each next one adds
    a softplus (non-negative) increment.
    """

    def __init__(self, seq_len, pred_len, n_quantiles, hidden=64, dropout=0.0, eps=1e-5):
        super().__init__()
        self.pred_len = pred_len
        self.n_quantiles = n_quantiles
        self.eps = eps
        self.net = nn.Sequential(
            nn.Linear(seq_len + pred_len, hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),  # Dropout(0) still draws random numbers
            nn.Linear(hidden, pred_len * n_quantiles),
        )

    def forward(self, x, point):
        # x: (B, L, C_in), point: (B, H, C)
        C = point.shape[-1]
        if x.shape[-1] != C:  # more input than output channels: the targets are the last ones
            x = x[..., -C:]
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True, unbiased=False) + self.eps
        z = torch.cat([(x - mu) / sd, (point - mu) / sd], dim=1)          # (B, L+H, C)
        raw = self.net(z.transpose(1, 2))                                  # (B, C, H*Q)
        raw = raw.view(raw.shape[0], C, self.pred_len, self.n_quantiles)   # (B, C, H, Q)
        offsets = torch.cat([raw[..., :1], raw[..., :1] + torch.cumsum(F.softplus(raw[..., 1:]), dim=-1)], dim=-1)
        offsets = offsets * sd.transpose(1, 2).unsqueeze(-1)              # back to the data scale
        return (point.transpose(1, 2).unsqueeze(-1) + offsets).permute(0, 2, 1, 3)  # (B, H, C, Q)


class QuantileForecastModel(nn.Module):
    """Backbone + :class:`QuantileHead`; ``forward`` returns ``(point, quantiles)``.

    ``point`` is the backbone's forecast of the last ``pred_len`` steps, shape (B, H, C);
    ``quantiles`` has shape (B, H, C, Q). With ``detach_point`` the quantile loss does not
    reach the backbone (the point forecast is trained by the point loss only).
    """

    def __init__(self, backbone, head, pred_len, detach_point=False):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.pred_len = pred_len
        self.detach_point = detach_point

    def forward(self, x_enc, *args, **kwargs):
        # the backbone gets every argument unchanged (most take x_mark_enc, x_dec, x_mark_dec; CycleNet a cycle index first)
        out = self.backbone(x_enc, *args, **kwargs)
        point = out[:, -self.pred_len:, :]
        q = self.head(x_enc, point.detach() if self.detach_point else point)
        return point, q

    def __getattr__(self, name):
        # attributes the training loop reads from the model (e.g. ``input_size``) come from the backbone
        try:
            return super().__getattr__(name)
        except AttributeError:
            backbone = self.__dict__.get("_modules", {}).get("backbone")
            if backbone is None:
                raise
            return getattr(backbone, name)
