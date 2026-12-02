"""BlockSparse AIFI with bidirectional cross-scale detail transport."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .aifi_block_sparse import AIFI_BlockSparse

__all__ = ("AIFI_ScaleTransport",)


class AIFI_ScaleTransport(AIFI_BlockSparse):
    """Read an overlapping P3 window through P4 anchors; refine P5 and P3."""

    _P4_SIDE = 2
    _P3_SIDE = 4
    _HALO = 1
    _MAX_GAIN = 0.5

    def __init__(self, channels, cm=1024, num_heads=8, detail_dim=64, detail_heads=4, init_gain=0.125):
        c3, c4, c5 = channels
        super().__init__(c5, cm, num_heads)
        if detail_dim < 1 or detail_heads < 1 or detail_dim % detail_heads:
            raise ValueError("detail_dim must be a positive multiple of detail_heads")
        if not 0 < init_gain < self._MAX_GAIN:
            raise ValueError(f"init_gain must be between zero and {self._MAX_GAIN}")

        self.detail_heads = detail_heads
        self.detail_dim = detail_dim
        self.detail_head_dim = detail_dim // detail_heads
        self.window_side = self._P3_SIDE + 2 * self._HALO
        self.p4_query = nn.Conv2d(c4, detail_dim, 1, bias=False)
        self.p5_context = nn.Conv2d(c5, detail_dim, 1, bias=False)
        self.p3_key_value = nn.Conv2d(c3, 2 * detail_dim, 1, bias=False)
        self.p5_out = nn.Linear(self._P4_SIDE ** 2 * detail_dim, c5, bias=False)
        self.p3_out = nn.Linear(detail_dim, c3, bias=False)
        gain_logit = math.atanh(init_gain / self._MAX_GAIN)
        self.p5_gain = nn.Parameter(torch.full((1, c5, 1, 1), gain_logit))
        self.p3_gain = nn.Parameter(torch.full((1, c3, 1, 1), gain_logit))

        # The four P4 anchors are centered over their corresponding 2x2 P3 phases.
        anchors = 2 * torch.arange(self._P4_SIDE) + 0.5
        window = torch.arange(self.window_side) - self._HALO
        offset = anchors[:, None] - window[None, :]
        distance_sq = offset[:, None, :, None].square() + offset[None, :, None, :].square()
        prior = -distance_sq.reshape(self._P4_SIDE ** 2, self.window_side ** 2) / 8
        self.relative_bias = nn.Parameter(prior.unsqueeze(0).repeat(detail_heads, 1, 1))

        core = torch.arange(self._P3_SIDE) + self._HALO
        core_indices = (core[:, None] * self.window_side + core[None, :]).flatten()
        self.register_buffer("core_indices", core_indices, persistent=False)

    def _valid_window(self, height, width, device):
        """Exclude padding from the four anchors' read windows."""
        side = self._P3_SIDE
        window = torch.arange(self.window_side, device=device) - self._HALO
        rows = side * torch.arange(height, device=device)[:, None] + window
        cols = side * torch.arange(width, device=device)[:, None] + window
        rows_valid = (rows >= 0) & (rows < height * side)
        cols_valid = (cols >= 0) & (cols < width * side)
        return (rows_valid[:, None, :, None] & cols_valid[None, :, None, :]).reshape(height * width, -1)

    def forward(self, features):
        """Map [backbone P3, backbone P4, projected P5] to [encoded P5, refined P3]."""
        p3, p4, p5 = features
        batch, _, height, width = p5.shape
        if p3.shape[-2:] != (height * self._P3_SIDE, width * self._P3_SIDE) or p4.shape[-2:] != (
            height * self._P4_SIDE, width * self._P4_SIDE
        ):
            raise ValueError("AIFI_ScaleTransport expects aligned P3/P4/P5 grids (image sides divisible by 32)")

        encoded_p5 = super().forward(p5)
        sites = height * width
        heads, head_dim = self.detail_heads, self.detail_head_dim
        p4_side = self._P4_SIDE
        query = self.p4_query(p4).reshape(batch, heads, head_dim, height, p4_side, width, p4_side)
        query = query.permute(0, 3, 5, 1, 4, 6, 2).reshape(batch, sites, heads, p4_side ** 2, head_dim)
        context = self.p5_context(encoded_p5).flatten(2).transpose(1, 2).reshape(batch, sites, heads, 1, head_dim)
        query = query + context

        kv = F.unfold(self.p3_key_value(p3), self.window_side, padding=self._HALO, stride=self._P3_SIDE)
        kv = kv.reshape(batch, 2, heads, head_dim, self.window_side ** 2, sites)
        key, value = kv.permute(1, 0, 5, 2, 4, 3).unbind(0)
        query = F.normalize(query.float(), dim=-1).to(value.dtype)
        key = F.normalize(key.float(), dim=-1).to(value.dtype)
        affinity = (query @ key.transpose(-2, -1)).float() * math.sqrt(head_dim)
        affinity = affinity + self.relative_bias.float()

        # Read overlapping neighborhoods; compare each slot with the unweighted central detail.
        valid = self._valid_window(height, width, p3.device)
        read_weights = affinity.masked_fill(~valid[:, None, None, :], float("-inf")).softmax(dim=-1)
        slots = read_weights.to(value.dtype) @ value
        core_mean = value.index_select(-2, self.core_indices).mean(dim=-2, keepdim=True)
        detail = slots - core_mean
        coarse = detail.transpose(2, 3).reshape(batch, sites, p4_side ** 2 * self.detail_dim)
        coarse = self.p5_out(coarse).transpose(1, 2).reshape_as(encoded_p5)

        # Transpose the affinity and normalize over anchors. Each P3 site has one writeback.
        write_weights = affinity.index_select(-1, self.core_indices).transpose(-2, -1).softmax(dim=-1)
        fine = write_weights.to(detail.dtype) @ detail
        fine = fine - fine.mean(dim=-2, keepdim=True)
        side = self._P3_SIDE
        fine = fine.transpose(2, 3).reshape(batch, sites, side ** 2, self.detail_dim)
        fine = self.p3_out(fine).reshape(batch, height, width, side, side, p3.shape[1])
        fine = fine.permute(0, 5, 1, 3, 2, 4).reshape_as(p3)

        p5_gain = (self._MAX_GAIN * self.p5_gain.tanh()).to(coarse.dtype)
        p3_gain = (self._MAX_GAIN * self.p3_gain.tanh()).to(fine.dtype)
        return (encoded_p5 + (p5_gain * coarse).to(encoded_p5.dtype)).contiguous(), (
            p3 + (p3_gain * fine).to(p3.dtype)
        ).contiguous()
