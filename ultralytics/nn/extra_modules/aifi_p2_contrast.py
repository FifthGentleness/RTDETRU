"""P5-guided differential attention from native P2 to stride-8 P3."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.transformer import AIFI

__all__ = ('AIFI_P2Contrast',)


class AIFI_P2Contrast(AIFI):
    """Encode P5 with AIFI and refine P3 using aligned P2 detail windows.

    P3 supplies 16 queries per P5 cell. Encoded P5 conditions their content
    logits over an 8x8 P2 window plus a halo. Subtracting the position-only
    attention isolates the content-dependent detail. The P3 writeback is
    centered per cell before its bounded channel gain.
    """

    _P3_SIDE = 4
    _P2_SIDE = 8
    _MAX_GAIN = 0.5

    def __init__(self, channels, cm=1024, num_heads=8, detail_dim=48, detail_heads=4, halo=1, init_gain=0.125):
        p2_channels, p3_channels, p5_channels = channels
        super().__init__(p5_channels, cm, num_heads)
        if detail_heads < 1 or detail_dim < 1 or detail_dim % detail_heads:
            raise ValueError('detail_dim must be a positive multiple of detail_heads')
        if not isinstance(halo, int) or halo < 0:
            raise ValueError('halo must be a nonnegative number of P2 cells')
        if not 0 < init_gain < self._MAX_GAIN:
            raise ValueError(f'init_gain must be between zero and {self._MAX_GAIN}')

        self.detail_heads = detail_heads
        self.head_dim = detail_dim // detail_heads
        self.detail_scale = self.head_dim ** -0.5
        self.halo = halo
        self.window_side = self._P2_SIDE + 2 * halo

        self.p3_query = nn.Conv2d(p3_channels, detail_dim, 1, bias=False)
        self.p5_query = nn.Conv2d(p5_channels, detail_dim, 1, bias=False)
        self.p2_key_value = nn.Conv2d(p2_channels, 2 * detail_dim, 1, bias=False)
        self.detail_out = nn.Conv2d(detail_dim, p3_channels, 1, bias=False)
        self.detail_gain = nn.Parameter(torch.full((1, p3_channels, 1, 1), math.atanh(init_gain / self._MAX_GAIN)))

        # A P3 query is centered between its two corresponding P2 sites on each axis.
        query_axis = 2 * torch.arange(self._P3_SIDE)
        key_axis = torch.arange(self.window_side) - halo
        relative = key_axis[None, :] - query_axis[:, None]
        side = self.window_side + 2 * (self._P3_SIDE - 1)
        offset = relative + halo + 2 * (self._P3_SIDE - 1)
        position_index = (offset[:, None, :, None] * side + offset[None, :, None, :]).reshape(
            self._P3_SIDE ** 2, self.window_side ** 2
        )
        self.register_buffer('position_index', position_index, persistent=False)

        # Initialize with Gaussian distance decay (sigma=2 P2 cells) and learn the table per head.
        offsets = torch.arange(side, dtype=torch.float32) - halo - 2 * (self._P3_SIDE - 1) - 0.5
        distance_sq = offsets[:, None].square() + offsets[None, :].square()
        self.relative_bias = nn.Parameter((-distance_sq / 8).reshape(1, -1).repeat(detail_heads, 1))

    def _valid_p2_sites(self, height, width, device):
        """Match the spatial order of unfold and mask pixels outside P2."""
        window = torch.arange(self.window_side, device=device) - self.halo
        rows = self._P2_SIDE * torch.arange(height, device=device)[:, None] + window
        cols = self._P2_SIDE * torch.arange(width, device=device)[:, None] + window
        valid_rows = (rows >= 0) & (rows < height * self._P2_SIDE)
        valid_cols = (cols >= 0) & (cols < width * self._P2_SIDE)
        return (valid_rows[:, None, :, None] & valid_cols[None, :, None, :]).reshape(
            height * width, self.window_side ** 2
        )

    def _read_detail(self, p2, p3, encoded_p5):
        batch, _, height, width = encoded_p5.shape
        sites = height * width
        heads, head_dim, side = self.detail_heads, self.head_dim, self._P3_SIDE
        query = self.p3_query(p3).reshape(batch, heads, head_dim, height, side, width, side)
        query = query.permute(0, 1, 3, 5, 4, 6, 2).reshape(batch, heads, sites, side ** 2, head_dim)
        context = self.p5_query(encoded_p5).reshape(batch, heads, head_dim, sites).transpose(-1, -2)
        query = query + context.unsqueeze(-2)

        detail = F.unfold(self.p2_key_value(p2), self.window_side, padding=self.halo, stride=self._P2_SIDE)
        detail = detail.reshape(batch, 2, heads, head_dim, self.window_side ** 2, sites)
        key, value = detail.permute(1, 0, 2, 5, 4, 3).unbind(0)

        valid = self._valid_p2_sites(height, width, p2.device)
        prior = self.relative_bias[:, self.position_index].float().unsqueeze(1)
        prior = prior.masked_fill(~valid[:, None, :], float('-inf'))
        with torch.autocast(device_type=p2.device.type, enabled=False):
            content = (query.float() @ key.float().transpose(-2, -1)) * self.detail_scale
            weights = (content + prior).softmax(dim=-1) - prior.softmax(dim=-1)
        update = weights.to(value.dtype) @ value
        update = update - update.mean(dim=-2, keepdim=True)

        update = update.reshape(batch, heads, height, width, side, side, head_dim)
        update = update.permute(0, 1, 6, 2, 4, 3, 5).reshape(batch, -1, height * side, width * side)
        gain = (self._MAX_GAIN * self.detail_gain.tanh()).to(p3.dtype)
        return gain * self.detail_out(update).to(p3.dtype)

    def forward(self, features):
        """Take [P2, P3, projected P5] and return [encoded P5, refined P3]."""
        p2, p3, p5 = features
        height, width = p5.shape[-2:]
        if p2.shape[-2:] != (height * self._P2_SIDE, width * self._P2_SIDE) or p3.shape[-2:] != (
            height * self._P3_SIDE, width * self._P3_SIDE
        ):
            raise ValueError('AIFI_P2Contrast expects stride-aligned P2/P3/P5 (image size divisible by 32)')

        encoded_p5 = super().forward(p5)
        return encoded_p5, p3 + self._read_detail(p2, p3, encoded_p5)
