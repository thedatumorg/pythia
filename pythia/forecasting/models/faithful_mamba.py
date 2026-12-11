# Embedding, encoder and normalisation adapted from https://github.com/thuml/Time-Series-Library (MIT License).
"""S-Mamba: bidirectional Mamba over variate tokens.

Each channel's whole input window is embedded as one token (as in iTransformer). A pair of
Mamba blocks reads the token sequence in both directions to mix information between
channels, and a feed-forward network encodes the temporal patterns of every token.

Reference
---------
Wang, Z., et al. (2024). Is Mamba effective for time series forecasting? Neurocomputing, 129178.
"""
import torch
import torch.nn as nn
from mamba_ssm import Mamba

from ..layers.Embed import DataEmbedding_inverted
from ..layers.Transformer_EncDec import Encoder


class BiMambaLayer(nn.Module):
    """Bidirectional Mamba mixing over the tokens, then a position-wise feed-forward network."""

    def __init__(self, configs):
        super().__init__()
        def mamba():
            return Mamba(d_model=configs.d_model, d_state=configs.d_state, d_conv=configs.d_conv, expand=configs.expand)

        self.forward_ssm, self.backward_ssm = mamba(), mamba()
        self.feed_forward = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU() if configs.activation == "relu" else nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, configs.d_model),
            nn.Dropout(configs.dropout),
        )
        self.norm_mix, self.norm_ff = nn.LayerNorm(configs.d_model), nn.LayerNorm(configs.d_model)

    def forward(self, tokens, attn_mask=None, tau=None, delta=None):
        reverse = torch.flip(self.backward_ssm(torch.flip(tokens, [1])), [1])
        mixed = self.norm_mix(tokens + self.forward_ssm(tokens) + reverse)
        return self.norm_ff(mixed + self.feed_forward(mixed)), None  # no attention weights


class Model(nn.Module):
    """``forward`` maps (B, seq_len, C) to (B, pred_len, C)."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len, self.use_norm = configs.pred_len, configs.use_norm
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        self.encoder = Encoder([BiMambaLayer(configs) for _ in range(configs.e_layers)],
                               norm_layer=nn.LayerNorm(configs.d_model))
        self.projector = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None, mask=None):
        n_channels = x_enc.shape[-1]
        if self.use_norm:
            mean = x_enc.mean(dim=1, keepdim=True).detach()
            x_enc = x_enc - mean
            std = torch.sqrt(x_enc.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / std
        tokens, _ = self.encoder(self.enc_embedding(x_enc, x_mark_enc))
        out = self.projector(tokens).transpose(1, 2)[..., :n_channels]  # drop the time-feature tokens
        return out * std + mean if self.use_norm else out
