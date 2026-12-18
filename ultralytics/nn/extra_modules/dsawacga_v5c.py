"""V5 ablation C: norm-preserving focusing with local enhancement before attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dsawacga_v5 import C2f_DSAWACGA_v5


class FocusedLinearAttentionV5C(nn.Module):
    """Reuse the initialized V5 projections so weights and initialization stay comparable."""

    def __init__(self, attention):
        super().__init__()
        self.qkv = attention.qkv
        self.dwc = attention.dwc
        self.proj = attention.proj
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.focusing_factor = attention.focusing_factor

    def _focus(self, x):
        # Preserve each spatial token's L2 norm across all channels before splitting heads.
        x = F.relu(x) + 1e-6
        return F.normalize(x.pow(self.focusing_factor), dim=1, eps=1e-18) * x.norm(dim=1, keepdim=True)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=1)
        v = v + self.dwc(v)
        b, c, h, w = v.shape

        def heads(t):
            return t.reshape(b, self.num_heads, self.head_dim, h * w).transpose(-1, -2)

        # Keep powers and spatial reductions in FP32 under mixed precision.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dtype = torch.float32 if v.dtype in (torch.float16, torch.bfloat16) else v.dtype
            q = heads(self._focus(q.to(dtype)))
            k = heads(self._focus(k.to(dtype)))
            values = heads(v.to(dtype))
            kv = k.transpose(-1, -2) @ values
            denominator = q @ k.sum(dim=2).unsqueeze(-1)
            out = (q @ kv) / (denominator + 1e-6)

        return self.proj(out.transpose(-1, -2).reshape(b, c, h, w).to(v.dtype))


class C2f_DSAWACGA_v5C(C2f_DSAWACGA_v5):
    """Change only the global attention in each repeated V5 block."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        for block in self.m:
            mixer = block.mixer.global_mixer
            mixer.FFC = FocusedLinearAttentionV5C(mixer.FFC)
