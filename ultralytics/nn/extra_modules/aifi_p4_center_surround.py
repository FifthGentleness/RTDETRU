"""P5 global AIFI with a local, signed P4 read before the feed-forward layer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..modules.transformer import AIFI

__all__ = ("AIFI_P4CenterSurround",)


class AIFI_P4CenterSurround(AIFI):
    """Compare the aligned 2x2 P4 cell with its one-site surround for each P5 query."""

    def __init__(self, channels, cm=1024, num_heads=8, read_width=64, read_heads=4):
        p4_channels, p5_channels = channels
        super().__init__(p5_channels, cm, num_heads)
        if read_width < 1 or read_heads < 1 or read_width % read_heads:
            raise ValueError("read_width must be a positive multiple of read_heads")
        self.read_heads = read_heads
        self.head_dim = read_width // read_heads
        self.read_query = nn.Linear(p5_channels, read_width, bias=False)
        self.read_kv = nn.Conv2d(p4_channels, 2 * read_width, 1, bias=False)
        self.read_out = nn.Linear(read_width, p5_channels, bias=False)
        self.offset_bias = nn.Parameter(torch.zeros(read_heads, 1, 16))
        self.gain_logit = nn.Parameter(torch.full((p5_channels,), -math.log(3.0)))

        # F.unfold enumerates the 4x4 window in row-major order.
        core = torch.zeros(4, 4, dtype=torch.bool)
        core[1:3, 1:3] = True
        self.register_buffer("core", core.flatten(), persistent=False)

    def _read_contrast(self, tokens, p4):
        batch, sites, _ = tokens.shape
        query = self.read_query(tokens).reshape(batch, sites, self.read_heads, self.head_dim).transpose(1, 2)
        windows = F.unfold(self.read_kv(p4), kernel_size=4, padding=1, stride=2)
        # Both populations use the same query and K/V projections.
        key, value = windows.reshape(batch, 2, self.read_heads, self.head_dim, 16, sites).permute(
            1, 0, 2, 5, 4, 3
        ).unbind(0)
        logits = torch.einsum("bhnd,bhnkd->bhnk", query, key) * (self.head_dim ** -0.5)
        logits = logits + self.offset_bias.to(logits.dtype)

        valid = F.unfold(p4.new_ones((1, 1, *p4.shape[-2:])), kernel_size=4, padding=1, stride=2)
        ring = valid.transpose(1, 2).bool() & ~self.core
        # An isolated 1x1 P5 site has no surround. Identical reads give zero contrast.
        ring = torch.where(ring.any(dim=-1, keepdim=True), ring, self.core)
        softmax_dtype = torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype
        center_weights = logits.masked_fill(~self.core, -torch.inf).softmax(-1, dtype=softmax_dtype)
        ring_weights = logits.masked_fill(~ring, -torch.inf).softmax(-1, dtype=softmax_dtype)
        weights = (center_weights - ring_weights).to(value.dtype)
        contrast = torch.einsum("bhnk,bhnkd->bhnd", weights, value)
        return self.read_out(contrast.transpose(1, 2).reshape(batch, sites, -1))

    def forward(self, features):
        p4, p5 = features
        batch, channels, height, width = p5.shape
        if p4.shape[-2:] != (2 * height, 2 * width):
            raise ValueError("AIFI_P4CenterSurround expects P4 at twice the P5 height and width")

        tokens = p5.flatten(2).transpose(1, 2)
        pos = self.build_2d_sincos_position_embedding(width, height, channels).to(p5)
        qk = tokens + pos
        attended = self.ma(qk, qk, value=tokens)[0]
        tokens = self.norm1(tokens + self.dropout1(attended))

        gain = 0.5 * self.gain_logit.sigmoid().to(tokens.dtype)
        tokens = tokens + gain * self._read_contrast(tokens, p4)
        ffn = self.fc2(self.dropout(self.act(self.fc1(tokens))))
        tokens = self.norm2(tokens + self.dropout2(ffn))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
