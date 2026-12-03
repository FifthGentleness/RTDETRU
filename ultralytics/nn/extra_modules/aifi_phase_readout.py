"""Stride-8 readout of the P5 BlockSparse AIFI in the FSV7 encoder.

AnyUp (ICLR 2026) motivates windowed fine-query/coarse-value attention.
LoftUp (ICCV 2025) motivates conditioning a read on its fine coordinates.
Here each fused f3 token reads a correction relative to its own P5 cell.
The corrected f3 also feeds the bottom-up feature pyramid.
"""

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ("AIFI_PhaseReadout",)


class AIFI_PhaseReadout(nn.Module):
    """Read a 3x3 P5 neighborhood for each of a cell's 4x4 stride-8 queries."""

    stride_ratio = 4

    def __init__(self, channels, width=96, heads=4):
        super().__init__()
        c_fine, c_coarse = channels
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("width must be positive and divisible by heads")
        self.heads = heads
        self.head_dim = width // heads
        self.query = nn.Conv2d(c_fine, width, 1, bias=False)
        self.key_value = nn.Conv2d(c_coarse, 2 * width, 1, bias=False)
        self.out = nn.Conv2d(width, c_fine, 1, bias=False)
        self.gain = nn.Parameter(torch.full((1, c_fine, 1, 1), 0.25))

        # Fine cell centers in coarse-grid coordinates, in the same row-major
        # order as the query packing and the 3x3 unfold below.
        subcell = (torch.arange(self.stride_ratio) + 0.5) / self.stride_ratio - 0.5
        offset = torch.arange(-1, 2)
        phase_yx = torch.cartesian_prod(subcell, subcell)
        neighbor_yx = torch.cartesian_prod(offset, offset)
        distance_sq = (phase_yx[:, None] - neighbor_yx).square().sum(dim=-1)
        self.phase_bias = nn.Parameter(-distance_sq.repeat(heads, 1, 1))

    def forward(self, features):
        fine, coarse = features
        batch, _, h, w = coarse.shape
        stride, heads, dim = self.stride_ratio, self.heads, self.head_dim
        if fine.shape[-2:] != (stride * h, stride * w):
            raise ValueError("AIFI_PhaseReadout expects f3 at four times the P5 height and width")

        # [batch, heads, coarse cells, fine positions per cell, head channels]
        q = self.query(fine).reshape(batch, heads, dim, h, stride, w, stride)
        q = q.permute(0, 1, 3, 5, 4, 6, 2).reshape(batch, heads, h * w, stride**2, dim)
        kv = F.unfold(self.key_value(coarse), kernel_size=3, padding=1)
        kv = kv.reshape(batch, 2, heads, dim, 9, h * w)
        keys, values = kv.permute(1, 0, 2, 5, 4, 3).unbind(0)

        q = F.normalize(q, dim=-1, eps=1e-6)
        keys = F.normalize(keys, dim=-1, eps=1e-6)
        scores = (q @ keys.transpose(-1, -2)) * dim**0.5
        scores = scores + self.phase_bias[None, :, None].to(scores.dtype)
        valid = F.unfold(coarse.new_ones((1, 1, h, w)), kernel_size=3, padding=1)
        valid = valid.transpose(1, 2).reshape(1, 1, h * w, 1, 9).bool()
        weights = scores.masked_fill(~valid, float("-inf")).softmax(dim=-1)

        # Difference before summation makes a spatially constant P5 give zero
        # correction, including at borders; position alone cannot invent detail.
        delta = weights @ (values - values[..., 4:5, :])
        delta = delta.reshape(batch, heads, h, w, stride, stride, dim)
        delta = delta.permute(0, 1, 6, 2, 4, 3, 5).reshape(batch, heads * dim, stride * h, stride * w)
        update = self.out(delta)
        return fine + self.gain.tanh().to(update.dtype) * update
