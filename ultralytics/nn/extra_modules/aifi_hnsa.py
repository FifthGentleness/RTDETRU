"""Hierarchical Native-Sparse & Cross-Scale AIFI (HNSA-AIFI).

Designed for VisDrone aerial detection on top of DSAWACGAv5 + P2SPDOKMFSV7:
1. Preserves Block-Sparse Softmax (CVPR 2026) instead of replacing softmax or
   over-smoothing P5, while fixing 1x4 raster-strip blindness via isotropic 2x2
   spatial blocks + deterministic 3x3 local neighborhood union.
2. Replaces pure mean-pool routing (which dilutes isolated <8px targets) with
   magnitude-preserving Max+Mean Salient Block Descriptors.
3. Adds Native Sparse Attention (NSA, ACL 2025 Best Paper) differentiable
   coarse-block compression and non-zero-initialized input-conditioned per-head
   branch gating (eliminating zero-init gradient deadlocks).
4. Injects compact cross-scale P4->P5 localization evidence inside P5 AIFI
   (MuViT, CVPR 2026) and deploys top-down semantic-guided 4x4 gather-sparse
   AIFI at P4 (40x40), upgrading Y5 and Y4 without perturbing raw P2/P3 before
   CCFFP2V7.
5. Replaces pointwise FFN with ConvGRN-FFN (3x3 depthwise spatial continuity +
   ConvNeXt V2 Global Response Normalization, CVPR 2023) to sharpen sparse tiny
   foreground channels against uniform background saturation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ('AIFI_HNSAP5', 'AIFI_HNSAP4')


def _build_2d_sincos_pe(w, h, embed_dim, device, dtype, temperature=10000.0):
    """Build [1, embed_dim, h, w] 2D sine-cosine positional embedding."""
    if embed_dim % 4 != 0:
        raise ValueError(f'embed_dim ({embed_dim}) must be divisible by 4')
    grid_w = torch.arange(int(w), device=device, dtype=torch.float32)
    grid_h = torch.arange(int(h), device=device, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, device=device, dtype=torch.float32) / pos_dim
    omega = 1.0 / (temperature ** omega)
    out_w = grid_w.flatten()[..., None] @ omega[None]
    out_h = grid_h.flatten()[..., None] @ omega[None]
    pe = torch.cat([torch.sin(out_w), torch.cos(out_w),
                    torch.sin(out_h), torch.cos(out_h)], dim=1)
    # Match AIFI_BlockSparse grid_w/grid_h flatten convention on [1, H*W, C] -> [1, C, H, W]
    return pe.transpose(0, 1).reshape(1, embed_dim, int(h), int(w)).to(dtype=dtype)


class ConvGRNFFN(nn.Module):
    """Spatial 3x3 DWConv + Global Response Normalization (ConvNeXt V2) FFN."""

    def __init__(self, dim, cm=1024, dropout=0.0, act=nn.GELU()):
        super().__init__()
        self.dim = int(dim)
        self.cm = int(cm)
        self.fc1 = nn.Linear(self.dim, self.cm)
        self.act = act
        self.dwconv = nn.Conv2d(self.cm, self.cm, kernel_size=3, padding=1, groups=self.cm)
        self.dw_scale = nn.Parameter(torch.full((1, self.cm, 1, 1), 0.1))
        self.grn_gamma = nn.Parameter(torch.full((1, self.cm, 1, 1), 0.05))
        self.grn_beta = nn.Parameter(torch.zeros(1, self.cm, 1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(self.cm, self.dim)

    def forward(self, x, h, w):
        b, n, _ = x.shape
        hid = self.act(self.fc1(x)).transpose(1, 2).reshape(b, self.cm, h, w)
        hid = hid + self.dw_scale.to(hid.dtype) * self.dwconv(hid)

        with torch.autocast(device_type=x.device.type, enabled=False):
            hf = hid.float()
            gx = torch.norm(hf, p=2, dim=(2, 3), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
            grn = (self.grn_gamma.float() * (hf * nx) + self.grn_beta.float()).to(hid.dtype)
        hid = hid + grn

        hid = hid.reshape(b, self.cm, n).transpose(1, 2)
        return self.fc2(self.dropout(hid))


class AIFI_HNSAP5(nn.Module):
    """P5 Hierarchical Native-Sparse + Cross-Scale P4 Evidence AIFI.

    Accepts [P4_proj, P5_proj] (or single P5_proj) and outputs encoded P5 [B, C, H5, W5].
    """

    def __init__(self, channels, cm=1024, num_heads=8, topk=4, p4_topk=2, dropout=0.0):
        super().__init__()
        if isinstance(channels, (list, tuple)):
            if len(channels) == 2:
                c4, c5 = int(channels[0]), int(channels[1])
            elif len(channels) == 1:
                c4, c5 = None, int(channels[0])
            else:
                raise ValueError(f'AIFI_HNSAP5 expects 1 or 2 input channels, got {channels}')
        else:
            c4, c5 = None, int(channels)

        if c5 % num_heads != 0:
            raise ValueError(f'c5 ({c5}) must be divisible by num_heads ({num_heads})')

        self.c4 = c4
        self.c5 = c5
        self.num_heads = int(num_heads)
        self.head_dim = c5 // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.topk = int(topk)
        self.p4_topk = int(p4_topk)

        self.qkv = nn.Linear(c5, 3 * c5)
        self.proj = nn.Linear(c5, c5)
        self.attn_drop = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # NSA differentiable coarse block compression over 2x2 [mean, max] descriptors.
        self.coarse_proj = nn.Linear(2 * c5, c5)
        self.coarse_norm = nn.LayerNorm(c5)
        self.coarse_kv = nn.Linear(c5, 2 * c5)

        # Cross-scale P4 -> P5 fine localization readout.
        self.has_p4 = c4 is not None
        if self.has_p4:
            self.p4_kv = nn.Linear(c4, 2 * c5)
            self.branch_gate = nn.Linear(c5, 3 * self.num_heads)
            nn.init.zeros_(self.branch_gate.weight)
            with torch.no_grad():
                bias = self.branch_gate.bias.view(3, self.num_heads)
                bias[0].fill_(2.0)   # fine 2x2+3x3 block-sparse (~0.88)
                bias[1].fill_(-1.4)  # coarse global compressed (~0.20)
                bias[2].fill_(-1.7)  # P4 fine localization (~0.15)
        else:
            self.branch_gate = nn.Linear(c5, 2 * self.num_heads)
            nn.init.zeros_(self.branch_gate.weight)
            with torch.no_grad():
                bias = self.branch_gate.bias.view(2, self.num_heads)
                bias[0].fill_(2.0)
                bias[1].fill_(-1.4)

        self.norm1 = nn.LayerNorm(c5)
        self.norm2 = nn.LayerNorm(c5)
        self.ffn = ConvGRNFFN(c5, cm=cm, dropout=dropout)

        self._spatial_cache = {}

    def _get_spatial_meta(self, h, w, device):
        key = (h, w, str(device))
        if key not in self._spatial_cache:
            hp = math.ceil(h / 2) * 2
            wp = math.ceil(w / 2) * 2
            bh, bw = hp // 2, wp // 2
            ys = torch.arange(h, device=device)
            xs = torch.arange(w, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            gy_f, gx_f = gy.reshape(-1), gx.reshape(-1)
            bid = (gy_f // 2) * bw + (gx_f // 2)
            local_3x3 = ((gy_f[:, None] - gy_f[None, :]).abs() <= 1) & (
                (gx_f[:, None] - gx_f[None, :]).abs() <= 1
            )
            valid_2d = torch.zeros(hp, wp, dtype=torch.bool, device=device)
            valid_2d[:h, :w] = True
            blk_valid = valid_2d.view(bh, 2, bw, 2).permute(0, 2, 1, 3).reshape(1, bh * bw, 4)

            self._spatial_cache[key] = (
                hp, wp, bh, bw, bid, local_3x3, blk_valid
            )
        return self._spatial_cache[key]

    def _p4_cross_attend(self, q, p4, h, w, hp, wp, bh, bw, topk_p4_blk):
        """Compact gather cross-attention from P5 2x2 blocks to P4 4x4 blocks."""
        b, h_heads, n5, d = q.shape
        _, c4, h4, w4 = p4.shape
        hp4, wp4 = bh * 4, bw * 4
        ph4, pw4 = hp4 - h4, wp4 - w4

        pos4 = _build_2d_sincos_pe(w4, h4, c4, p4.device, p4.dtype)
        # Position enters K only; V stays translation-equivariant.
        p4_k_in = p4 + pos4
        p4_v_in = p4

        if ph4 or pw4:
            p4_k_in = F.pad(p4_k_in, (0, pw4, 0, ph4))
            p4_v_in = F.pad(p4_v_in, (0, pw4, 0, ph4))

        m = bh * bw
        # [B, C4, bh, 4, bw, 4] -> [B, M, 16, C4]
        p4_k_blk = p4_k_in.view(b, c4, bh, 4, bw, 4).permute(0, 2, 4, 3, 5, 1).reshape(b, m * 16, c4)
        p4_v_blk = p4_v_in.view(b, c4, bh, 4, bw, 4).permute(0, 2, 4, 3, 5, 1).reshape(b, m * 16, c4)

        w_kv, b_kv = self.p4_kv.weight, self.p4_kv.bias
        wk, wv = w_kv.chunk(2, dim=0)
        bk, bv = (b_kv.chunk(2, dim=0) if b_kv is not None else (None, None))
        k4 = F.linear(p4_k_blk, wk, bk).view(b, m * 16, h_heads, d).transpose(1, 2)
        v4 = F.linear(p4_v_blk, wv, bv).view(b, m * 16, h_heads, d).transpose(1, 2)

        # Valid mask for P4 4x4 blocks
        if ph4 or pw4:
            v4_2d = torch.zeros(hp4, wp4, dtype=torch.bool, device=p4.device)
            v4_2d[:h4, :w4] = True
            p4_blk_valid = v4_2d.view(bh, 4, bw, 4).permute(0, 2, 1, 3).reshape(m, 16)
        else:
            p4_blk_valid = torch.ones(m, 16, dtype=torch.bool, device=p4.device)

        k1 = topk_p4_blk.shape[-1]
        key_tok = (topk_p4_blk.unsqueeze(-1) * 16 + torch.arange(16, device=p4.device).view(1, 1, 1, 16)).view(b, m, k1 * 16)
        kt = key_tok.unsqueeze(1).expand(-1, h_heads, -1, -1).reshape(b, h_heads, m * k1 * 16, 1).expand(-1, -1, -1, d)
        k4_g = k4.gather(2, kt).view(b, h_heads, m, k1 * 16, d)
        v4_g = v4.gather(2, kt).view(b, h_heads, m, k1 * 16, d)

        key_valid = p4_blk_valid.reshape(-1)[key_tok.reshape(-1)].view(b, m, k1 * 16)

        # Gather P5 queries in 2x2 block order without index_copy_
        q_2d = q.reshape(b, h_heads, h, w, d)
        ph, pw = hp - h, wp - w
        if ph or pw:
            q_2d = F.pad(q_2d, (0, 0, 0, pw, 0, ph))
        q_blk = q_2d.view(b, h_heads, bh, 2, bw, 2, d).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, h_heads, m, 4, d)

        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = torch.matmul(q_blk.float(), k4_g.float().transpose(-2, -1)) * self.scale
            logits = logits.masked_fill(~key_valid[:, None, :, None, :], -1e4)
            attn = self.attn_drop(logits.softmax(dim=-1))
            o_blk = torch.matmul(attn, v4_g.float()).to(q.dtype)  # [B, H, M, 4, d]

        o_2d = o_blk.view(b, h_heads, bh, bw, 2, 2, d).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, h_heads, hp, wp, d)
        if ph or pw:
            o_2d = o_2d[:, :, :h, :w, :]
        return o_2d.reshape(b, h_heads, n5, d)

    def forward(self, features):
        if isinstance(features, (list, tuple)):
            p4, p5 = (features[0], features[1]) if len(features) == 2 else (None, features[0])
        else:
            p4, p5 = None, features

        b, c, h, w = p5.shape
        if c != self.c5:
            raise ValueError(f'AIFI_HNSAP5 expected {self.c5} channels, got {c}')

        n = h * w
        heads, d = self.num_heads, self.head_dim
        hp, wp, bh, bw, bid, local_3x3, blk_valid = self._get_spatial_meta(h, w, p5.device)
        m = bh * bw

        pos5 = _build_2d_sincos_pe(w, h, c, p5.device, p5.dtype)
        src_2d = p5 + pos5
        src = src_2d.flatten(2).transpose(1, 2)  # [B, N, C]

        # Partition into 2x2 spatial blocks for salient routing & coarse compression
        ph, pw = hp - h, wp - w
        src_pad = F.pad(src_2d, (0, pw, 0, ph)) if (ph or pw) else src_2d
        blk = src_pad.view(b, c, bh, 2, bw, 2).permute(0, 2, 4, 3, 5, 1).reshape(b, m, 4, c)

        blk_count = blk_valid.sum(dim=-1, keepdim=True).clamp_min(1).to(blk.dtype)
        blk_mean = (blk * blk_valid.unsqueeze(-1).to(blk.dtype)).sum(dim=2) / blk_count
        blk_max = blk.masked_fill(~blk_valid.unsqueeze(-1), float('-inf')).amax(dim=2)

        # Saliency-preserving routing descriptor (no L2 norm -> preserves activation magnitude)
        desc = 0.5 * (blk_mean + blk_max)
        with torch.autocast(device_type=p5.device.type, enabled=False):
            block_logits = torch.matmul(desc.float(), desc.float().transpose(-2, -1)) * self.scale
        topk = min(self.topk, m)
        topk_idx = block_logits.topk(k=topk, dim=-1).indices  # [B, M, topk]

        block_mask = torch.zeros(b, m, m, dtype=torch.bool, device=p5.device)
        block_mask.scatter_(-1, topk_idx, True)
        eye = torch.eye(m, dtype=torch.bool, device=p5.device)
        block_mask = block_mask | eye.unsqueeze(0)

        # Expand to token mask in raster order + deterministic 3x3 local window union
        fine_mask = block_mask[:, bid[:, None], bid[None, :]] | local_3x3.unsqueeze(0)

        qkv = self.qkv(src).chunk(3, dim=-1)
        q, k, v = [t.view(b, n, heads, d).transpose(1, 2) for t in qkv]

        # Branch 1: Fine 2x2 block-sparse + 3x3 local attention
        with torch.autocast(device_type=p5.device.type, enabled=False):
            logits_fine = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            logits_fine = logits_fine.masked_fill(~fine_mask.unsqueeze(1), -1e4)
            attn_fine = self.attn_drop(logits_fine.softmax(dim=-1))
            o_fine = torch.matmul(attn_fine, v.float()).to(v.dtype)

        # Branch 2: NSA differentiable coarse-block compression attention (all M=100 blocks)
        coarse_tok = self.coarse_norm(self.coarse_proj(torch.cat([blk_mean, blk_max], dim=-1)))
        kc, vc = self.coarse_kv(coarse_tok).chunk(2, dim=-1)
        kc = kc.view(b, m, heads, d).transpose(1, 2)
        vc = vc.view(b, m, heads, d).transpose(1, 2)
        with torch.autocast(device_type=p5.device.type, enabled=False):
            logits_c = torch.matmul(q.float(), kc.float().transpose(-2, -1)) * self.scale
            attn_c = self.attn_drop(logits_c.softmax(dim=-1))
            o_coarse = torch.matmul(attn_c, vc.float()).to(v.dtype)

        # Branch 3: Cross-scale P4 -> P5 fine localization readout
        if self.has_p4 and p4 is not None and p4.shape[-2:] == (2 * h, 2 * w):
            # Force own block + top p4_topk other blocks
            p4_logits = block_logits.masked_fill(eye.unsqueeze(0), 1e9)
            k_p4 = min(self.p4_topk + 1, m)
            topk_p4_blk = p4_logits.topk(k=k_p4, dim=-1).indices  # [B, M, k_p4]
            o_p4 = self._p4_cross_attend(q, p4, h, w, hp, wp, bh, bw, topk_p4_blk)
            gates = torch.sigmoid(self.branch_gate(src)).view(b, n, 3, heads).permute(2, 0, 3, 1).unsqueeze(-1)
            mixed = gates[0] * o_fine + gates[1] * o_coarse + gates[2] * o_p4
        else:
            gates = torch.sigmoid(self.branch_gate(src)).view(b, n, 2, heads).permute(2, 0, 3, 1).unsqueeze(-1)
            mixed = gates[0] * o_fine + gates[1] * o_coarse

        attn_out = self.proj(mixed.transpose(1, 2).reshape(b, n, c))
        src = self.norm1(src + self.dropout1(attn_out))
        src = self.norm2(src + self.dropout2(self.ffn(src, h, w)))
        return src.transpose(1, 2).reshape(b, c, h, w).contiguous()


class AIFI_HNSAP4(nn.Module):
    """P4 Top-Down Semantic-Guided 4x4 Gather Block-Sparse + NSA Coarse AIFI.

    Accepts [Y5_up, P4_proj] -> refined P4 [B, C4, H4, W4] via Pre-Norm +
    non-zero LayerScale so P4_proj's BN-calibrated identity stream stays intact.
    """

    def __init__(self, channels, cm=512, num_heads=8, topk=4, dropout=0.0):
        super().__init__()
        if isinstance(channels, (list, tuple)):
            c_y5, c4 = int(channels[0]), int(channels[1])
        else:
            c_y5, c4 = int(channels), int(channels)

        if c4 % num_heads != 0:
            raise ValueError(f'c4 ({c4}) must be divisible by num_heads ({num_heads})')

        self.c_y5 = c_y5
        self.c4 = c4
        self.num_heads = int(num_heads)
        self.head_dim = c4 // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.topk = int(topk)

        self.norm1 = nn.LayerNorm(c4)
        self.y5_norm = nn.LayerNorm(c_y5)
        self.y5_proj = nn.Linear(c_y5, c4, bias=False) if c_y5 != c4 else nn.Identity()

        self.qkv = nn.Linear(c4, 3 * c4)
        self.proj = nn.Linear(c4, c4)
        self.attn_drop = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # NSA coarse branch over 4x4 [mean, max] blocks
        self.coarse_proj = nn.Linear(2 * c4, c4)
        self.coarse_norm = nn.LayerNorm(c4)
        self.coarse_kv = nn.Linear(c4, 2 * c4)

        self.branch_gate = nn.Linear(c4, 2 * self.num_heads)
        nn.init.zeros_(self.branch_gate.weight)
        with torch.no_grad():
            bias = self.branch_gate.bias.view(2, self.num_heads)
            bias[0].fill_(2.0)   # fine 4x4 gather-sparse (~0.88)
            bias[1].fill_(-1.4)  # coarse global compressed (~0.20)

        self.norm2 = nn.LayerNorm(c4)
        self.ffn = ConvGRNFFN(c4, cm=cm, dropout=dropout)

        # Non-zero LayerScale: immediate gradient flow from step 1
        self.ls1 = nn.Parameter(torch.full((1, 1, c4), 0.25))
        self.ls2 = nn.Parameter(torch.full((1, 1, c4), 0.25))

        self._meta_cache = {}

    def _get_meta(self, h, w, device):
        key = (h, w, str(device))
        if key not in self._meta_cache:
            hp = math.ceil(h / 4) * 4
            wp = math.ceil(w / 4) * 4
            bh, bw = hp // 4, wp // 4
            by = torch.arange(bh, device=device)[:, None, None, None] * 4 + torch.arange(4, device=device)[None, None, :, None]
            bx = torch.arange(bw, device=device)[None, :, None, None] * 4 + torch.arange(4, device=device)[None, None, None, :]
            blk_valid = ((by < h) & (bx < w)).reshape(bh * bw, 16)
            self._meta_cache[key] = (hp, wp, bh, bw, blk_valid)
        return self._meta_cache[key]

    def forward(self, features):
        if isinstance(features, (list, tuple)):
            y5_up, p4 = features[0], features[1]
        else:
            y5_up, p4 = None, features

        b, c, h, w = p4.shape
        if c != self.c4:
            raise ValueError(f'AIFI_HNSAP4 expected {self.c4} channels, got {c}')

        n = h * w
        heads, d = self.num_heads, self.head_dim
        hp, wp, bh, bw, blk_valid = self._get_meta(h, w, p4.device)
        m = bh * bw
        ph, pw = hp - h, wp - w

        pos = _build_2d_sincos_pe(w, h, c, p4.device, p4.dtype).flatten(2).transpose(1, 2)
        x_in = p4.flatten(2).transpose(1, 2)  # [B, N, C] position-free residual highway

        x_norm = self.norm1(x_in)
        qk_in = x_norm + pos

        # Top-down semantic guidance for routing & coarse block descriptors
        if y5_up is not None:
            g = self.y5_proj(self.y5_norm(y5_up.flatten(2).transpose(1, 2)))
            route_tok = qk_in + 0.5 * g
        else:
            route_tok = qk_in

        route_2d = route_tok.transpose(1, 2).reshape(b, c, h, w)
        route_pad = F.pad(route_2d, (0, pw, 0, ph)) if (ph or pw) else route_2d
        r_blk = route_pad.view(b, c, bh, 4, bw, 4).permute(0, 2, 4, 3, 5, 1).reshape(b, m, 16, c)

        bv = blk_valid.unsqueeze(0).unsqueeze(-1)
        blk_count = blk_valid.sum(dim=-1, keepdim=True).unsqueeze(0).clamp_min(1).to(r_blk.dtype)
        blk_mean = (r_blk * bv.to(r_blk.dtype)).sum(dim=2) / blk_count
        blk_max = r_blk.masked_fill(~bv, float('-inf')).amax(dim=2)

        desc = 0.5 * (blk_mean + blk_max)
        with torch.autocast(device_type=p4.device.type, enabled=False):
            block_logits = torch.matmul(desc.float(), desc.float().transpose(-2, -1)) * self.scale
            eye = torch.eye(m, dtype=torch.bool, device=p4.device)
            block_logits = block_logits.masked_fill(eye.unsqueeze(0), 1e9)
        k1 = min(self.topk + 1, m)
        sel = block_logits.topk(k=k1, dim=-1).indices  # [B, M, k1]

        # Q/K include pos; V uses pos-free x_norm
        w_qkv, b_qkv = self.qkv.weight, self.qkv.bias
        wq, wk, wv = w_qkv.chunk(3, dim=0)
        bq, bk, bv_lin = (b_qkv.chunk(3, dim=0) if b_qkv is not None else (None, None, None))
        q = F.linear(qk_in, wq, bq).view(b, n, heads, d).transpose(1, 2)
        k = F.linear(qk_in, wk, bk).view(b, n, heads, d).transpose(1, 2)
        v = F.linear(x_norm, wv, bv_lin).view(b, n, heads, d).transpose(1, 2)

        # Pad k/v in 4x4 block layout for compact gather
        k_blk_pad = F.pad(
            k.transpose(2, 3).reshape(b, c, h, w), (0, pw, 0, ph)
        ) if (ph or pw) else k.transpose(2, 3).reshape(b, c, h, w)
        v_blk_pad = F.pad(
            v.transpose(2, 3).reshape(b, c, h, w), (0, pw, 0, ph)
        ) if (ph or pw) else v.transpose(2, 3).reshape(b, c, h, w)

        k_blks = k_blk_pad.view(b, heads, d, bh, 4, bw, 4).permute(0, 1, 3, 5, 4, 6, 2).reshape(b, heads, m * 16, d)
        v_blks = v_blk_pad.view(b, heads, d, bh, 4, bw, 4).permute(0, 1, 3, 5, 4, 6, 2).reshape(b, heads, m * 16, d)

        key_tok = (sel.unsqueeze(-1) * 16 + torch.arange(16, device=p4.device).view(1, 1, 1, 16)).view(b, m, k1 * 16)
        kt = key_tok.unsqueeze(1).expand(-1, heads, -1, -1).reshape(b, heads, m * k1 * 16, 1).expand(-1, -1, -1, d)
        k_g = k_blks.gather(2, kt).view(b, heads, m, k1 * 16, d)
        v_g = v_blks.gather(2, kt).view(b, heads, m, k1 * 16, d)
        key_valid = blk_valid.reshape(-1)[key_tok.reshape(-1)].view(b, m, k1 * 16)

        q_2d = q.reshape(b, heads, h, w, d)
        if ph or pw:
            q_2d = F.pad(q_2d, (0, 0, 0, pw, 0, ph))
        q_blk = q_2d.view(b, heads, bh, 4, bw, 4, d).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, heads, m, 16, d)

        with torch.autocast(device_type=p4.device.type, enabled=False):
            logits_fine = torch.matmul(q_blk.float(), k_g.float().transpose(-2, -1)) * self.scale
            logits_fine = logits_fine.masked_fill(~key_valid[:, None, :, None, :], -1e4)
            attn_fine = self.attn_drop(logits_fine.softmax(dim=-1))
            o_blk = torch.matmul(attn_fine, v_g.float()).to(v.dtype)

        o_2d = o_blk.view(b, heads, bh, bw, 4, 4, d).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, heads, hp, wp, d)
        if ph or pw:
            o_2d = o_2d[:, :, :h, :w, :]
        o_fine = o_2d.reshape(b, heads, n, d)

        # Branch 2: NSA coarse compression over 4x4 blocks
        coarse_tok = self.coarse_norm(self.coarse_proj(torch.cat([blk_mean, blk_max], dim=-1)))
        kc, vc = self.coarse_kv(coarse_tok).chunk(2, dim=-1)
        kc = kc.view(b, m, heads, d).transpose(1, 2)
        vc = vc.view(b, m, heads, d).transpose(1, 2)
        with torch.autocast(device_type=p4.device.type, enabled=False):
            logits_c = torch.matmul(q.float(), kc.float().transpose(-2, -1)) * self.scale
            attn_c = self.attn_drop(logits_c.softmax(dim=-1))
            o_coarse = torch.matmul(attn_c, vc.float()).to(v.dtype)

        gates = torch.sigmoid(self.branch_gate(x_norm)).view(b, n, 2, heads).permute(2, 0, 3, 1).unsqueeze(-1)
        mixed = gates[0] * o_fine + gates[1] * o_coarse
        attn_out = self.proj(mixed.transpose(1, 2).reshape(b, n, c))

        x = x_in + self.ls1.to(x_in.dtype) * self.dropout1(attn_out)
        x = x + self.ls2.to(x.dtype) * self.dropout2(self.ffn(self.norm2(x), h, w))
        return x.transpose(1, 2).reshape(b, c, h, w).contiguous()
