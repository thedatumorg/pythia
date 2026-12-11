"""Training losses of the deep-learning forecasters."""
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# training losses of the deep-learning forecasters, chosen by name in model_config
# ("loss" for the point forecast, "quantile_loss" for the quantile forecasts)
# ---------------------------------------------------------------------------
class PinballLoss(nn.Module):
    """Mean pinball (quantile) loss over all quantile levels.

    ``pred`` has the quantile levels on the last axis, shape (..., Q); ``target`` has shape (...).
    """

    def __init__(self, quantiles):
        super().__init__()
        self.register_buffer("levels", torch.as_tensor(list(quantiles), dtype=torch.float32))

    def forward(self, pred, target):
        diff = target.unsqueeze(-1) - pred
        return torch.maximum(self.levels * diff, (self.levels - 1.0) * diff).mean()


POINT_LOSSES = {
    "mse": nn.MSELoss,
    "mae": nn.L1Loss,
    "huber": nn.HuberLoss,
    "smooth_l1": nn.SmoothL1Loss,
}

QUANTILE_LOSSES = {
    "pinball": PinballLoss,
}


def build_point_loss(spec="mse", **kwargs):
    """Point-forecast loss from a name in ``POINT_LOSSES`` (kwargs go to its constructor) or a callable."""
    if callable(spec):
        return spec
    name = str(spec).lower()
    if name not in POINT_LOSSES:
        raise ValueError(f"Unknown loss {spec!r}; choose from {sorted(POINT_LOSSES)} or pass a callable.")
    return POINT_LOSSES[name](**kwargs)


def build_quantile_loss(spec="pinball", quantiles=None, **kwargs):
    """Quantile-forecast loss from a name in ``QUANTILE_LOSSES`` or a callable ``f(pred[..., Q], target)``."""
    if callable(spec):
        return spec
    name = str(spec).lower()
    if name not in QUANTILE_LOSSES:
        raise ValueError(f"Unknown quantile_loss {spec!r}; choose from {sorted(QUANTILE_LOSSES)} or pass a callable.")
    return QUANTILE_LOSSES[name](quantiles, **kwargs)


class ForecastLoss(nn.Module):
    """Training objective of a forecaster: ``point_loss(point, y) + weight * quantile_loss(q, y)``.

    ``outputs`` is the point forecast, or a ``(point, quantiles)`` pair when the model has a quantile head.
    """

    def __init__(self, point_loss, quantile_loss=None, quantile_weight=1.0):
        super().__init__()
        self.point_loss = point_loss
        self.quantile_loss = quantile_loss
        self.quantile_weight = float(quantile_weight)

    def forward(self, outputs, target):
        if isinstance(outputs, tuple):
            point, q = outputs
            return self.point_loss(point, target) + self.quantile_weight * self.quantile_loss(q, target)
        return self.point_loss(outputs, target)
