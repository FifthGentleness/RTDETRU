"""Dense AIFI with query-conditioned elliptical spatial priors on selected heads."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.transformer import AIFI

__all__ = ('AIFI_SpatialPrior',)


class AIFI_SpatialPrior(AIFI):
    """Bias spatial heads by relative displacement and reserve the other heads for global context.

    Set ``adaptive=False`` for a learned, image-independent prior, or ``spatial_heads=0``
    to run the original AIFI. The original projection, normalization and FFN weights
    retain their state-dict names.
    """

    _MAX_PRECISION = 16.0

    def __init__(self, c1, cm=1024, num_heads=8, spatial_heads=4, adaptive=True):
        super().__init__(c1, cm, num_heads)
        if not 0 <= spatial_heads <= num_heads:
            raise ValueError('spatial_heads must be between zero and num_heads')
        self.spatial_heads = spatial_heads
        if spatial_heads:
            # Start with mild decay and different horizontal/vertical spans.
            first = torch.linspace(0.4, 1.0, spatial_heads)
            second = 1.4 - first
            prior = torch.stack(((first / self._MAX_PRECISION).logit(),
                                 (second / self._MAX_PRECISION).logit(), torch.zeros_like(first)), dim=-1)
            self.spatial_prior = nn.Parameter(prior)
        self.spatial_delta = nn.Linear(c1, 3 * spatial_heads, bias=False) if spatial_heads and adaptive else None
        if self.spatial_delta is not None:
            nn.init.zeros_(self.spatial_delta.weight)

    def _spatial_features(self, tokens, height, width):
        """Factor -ΔpᵀMΔp into five Q/K features up to a query-only constant."""
        batch, sites, _ = tokens.shape
        size = max(height - 1, width - 1, 1)
        rows = (torch.arange(height, device=tokens.device, dtype=torch.float32) - (height - 1) / 2) / size
        cols = (torch.arange(width, device=tokens.device, dtype=torch.float32) - (width - 1) / 2) / size
        y, x = (axis.flatten() for axis in torch.meshgrid(rows, cols, indexing='ij'))

        prior = self.spatial_prior[None, :, None, :]
        if self.spatial_delta is not None:
            delta = self.spatial_delta(tokens).reshape(batch, sites, self.spatial_heads, 3).transpose(1, 2)
            prior = prior + delta.float()
        prior = prior.expand(batch, -1, sites, -1).float()
        first, second, angle = prior.unbind(-1)
        first, second = self._MAX_PRECISION * first.sigmoid(), self._MAX_PRECISION * second.sigmoid()
        angle = (math.pi / 2) * angle.tanh()
        cos, sin = angle.cos(), angle.sin()
        xx = first * cos.square() + second * sin.square()
        xy = (first - second) * cos * sin
        yy = first * sin.square() + second * cos.square()

        query = torch.stack((-xx, -2 * xy, -yy, 2 * (xx * x + xy * y), 2 * (xy * x + yy * y)), dim=-1)
        key = torch.stack((x.square(), x * y, y.square(), x, y), dim=-1)
        return query, key

    def _attend_with_prior(self, tokens, pos, height, width):
        batch, sites, channels = tokens.shape
        heads, head_dim = self.ma.num_heads, self.ma.head_dim
        qk_weight, v_weight = self.ma.in_proj_weight.split((2 * channels, channels))
        qk_bias, v_bias = self.ma.in_proj_bias.split((2 * channels, channels))
        qk = F.linear(tokens + pos, qk_weight, qk_bias)
        query, key = qk.reshape(batch, sites, 2, heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        value = F.linear(tokens, v_weight, v_bias).reshape(batch, sites, heads, head_dim).transpose(1, 2)

        spatial_query, spatial_key = self._spatial_features(tokens, height, width)
        # Use five terms and pad the total head width for SDPA. A zero Q term leaves an
        # unrestricted head's semantic logits unchanged. No extra dense mask is needed.
        extra = 5 + (-(head_dim + 5) % 8)
        padded_dim = head_dim + extra
        spatial_query = F.pad(spatial_query * math.sqrt(padded_dim),
                              (0, extra - 5, 0, 0, 0, heads - self.spatial_heads))
        spatial_key = F.pad(spatial_key, (0, extra - 5)).expand(batch, heads, -1, -1)
        query = torch.cat((query * math.sqrt(padded_dim / head_dim), spatial_query.to(query.dtype)), dim=-1)
        key = torch.cat((key, spatial_key.to(key.dtype)), dim=-1)
        value = F.pad(value, (0, extra))
        dropout = self.ma.dropout if self.training else 0.0
        encoded = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout)[..., :head_dim]
        return self.ma.out_proj(encoded.transpose(1, 2).reshape(batch, sites, channels))

    def forward(self, x):
        if self.spatial_heads == 0:
            return super().forward(x)
        batch, channels, height, width = x.shape
        pos = self.build_2d_sincos_position_embedding(width, height, channels).to(x)
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.norm1(tokens + self.dropout1(self._attend_with_prior(tokens, pos, height, width)))
        ffn = self.fc2(self.dropout(self.act(self.fc1(tokens))))
        tokens = self.norm2(tokens + self.dropout2(ffn))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
