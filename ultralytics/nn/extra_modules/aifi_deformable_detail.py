"""AIFI detail readout for the fused stride-8 feature of FSV7."""

import math

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ("AIFI_DeformableDetail",)


class AIFI_DeformableDetail(nn.Module):
    """Read raw P2 detail at each f3 location, with P5 conditioning the offsets.

    The original P5 BlockSparse AIFI supplies coarse context. This branch uses
    the global/local separation of ConvNeur (CVPR 2026) and samples both keys and
    values at the same positions, following Lite DETR's KDA (CVPR 2023).
    """

    def __init__(self, channels, width=64, heads=4, max_offset=2.0):
        super().__init__()
        c3, c2, c5 = channels
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("width must be positive and divisible by heads")
        if not math.isfinite(max_offset) or max_offset < 0:
            raise ValueError("max_offset must be finite and nonnegative")

        self.heads = heads
        self.head_dim = width // heads
        self.max_offset = max_offset
        self.query = nn.Sequential(nn.Conv2d(c3, width, 1, bias=False), nn.GroupNorm(heads, width))
        self.context = nn.Sequential(nn.Conv2d(c5, width, 1, bias=False), nn.GroupNorm(heads, width))
        self.key_value = nn.Sequential(nn.Conv2d(c2, 2 * width, 1, bias=False), nn.GroupNorm(2 * heads, 2 * width))
        self.offset = nn.Conv2d(width, 8 * heads, 1, groups=heads)
        self.out = nn.Conv2d(width, c3, 1, bias=False)
        # Initial residual gain is 1/8, with a per-channel ceiling of 1/2.
        self.gain = nn.Parameter(torch.full((1, c3, 1, 1), -math.log(3)))
        nn.init.normal_(self.offset.weight, std=0.01)
        nn.init.zeros_(self.offset.bias)

        # Four P2 pixel centers within a stride-8 cell, plus its fixed center.
        self.register_buffer(
            "anchors", torch.tensor([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.0, 0.0]]),
            persistent=False,
        )

    def _sample_grid(self, offset_input, source_size):
        batch, _, height, width = offset_input.shape
        source_h, source_w = source_size
        device = offset_input.device
        y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                              torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
        # Map f3 cell centers to continuous P2 coordinates for align_corners=False.
        center = torch.stack(((x + 0.5) * (source_w / width), (y + 0.5) * (source_h / height)), dim=-1)
        offset = self.offset(offset_input).reshape(batch * self.heads, 4, 2, height, width)
        offset = offset.permute(0, 3, 4, 1, 2).float().tanh() * self.max_offset
        offset = F.pad(offset, (0, 0, 0, 1))  # The fifth point stays at the cell center.
        positions = center.unsqueeze(-2) + self.anchors.float() + offset
        grid = torch.stack((positions[..., 0] * (2 / source_w) - 1,
                            positions[..., 1] * (2 / source_h) - 1), dim=-1)
        return grid.reshape(batch * self.heads, height, 5 * width, 2)

    def forward(self, features):
        f3, p2, encoded_p5 = features
        batch, _, height, width = f3.shape
        source_h, source_w = p2.shape[-2:]
        query = self.query(f3)
        context = F.interpolate(self.context(encoded_p5), size=(height, width), mode="bilinear", align_corners=False)
        grid = self._sample_grid(query + 0.5 * context, (source_h, source_w))

        heads, dim = self.heads, self.head_dim
        kv = self.key_value(p2).reshape(batch, 2, heads, dim, source_h, source_w)
        kv = kv.transpose(1, 2).reshape(batch * heads, 2 * dim, source_h, source_w)
        # Float32 sampling preserves fractional coordinates under AMP and supports CPU eval.
        if kv.dtype in (torch.float16, torch.bfloat16):
            kv = kv.float()
        samples = F.grid_sample(kv, grid.to(kv.dtype), mode="bilinear", padding_mode="border", align_corners=False)
        keys, values = samples.reshape(batch, heads, 2 * dim, height, width, 5).split(dim, dim=2)
        query = query.reshape(batch, heads, dim, height, width, 1).to(keys.dtype)
        logits = (query * keys).sum(dim=2, keepdim=True) * (dim ** -0.5)
        mixed = (logits.softmax(dim=-1) * values).sum(dim=-1).reshape(batch, heads * dim, height, width)

        delta = self.out(mixed.to(f3.dtype)).to(f3.dtype)
        gain = 0.5 * self.gain.sigmoid().to(f3.dtype)
        return f3 + gain * delta
