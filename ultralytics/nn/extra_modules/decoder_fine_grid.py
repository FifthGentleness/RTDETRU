"""Fine-grid box refinement for the three-layer FSV7 RT-DETR decoder.

ReDHF (NeurIPS 2026, arXiv:2611.07994) motivates reading high-resolution features
separately from proposal selection. D-FINE (ICLR 2025, arXiv:2410.13842) motivates
predicting a distribution per side. Here the bin evidence comes from an image patch,
and the native RT-DETR coordinate losses supervise its expected displacement.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.head import RTDETRDecoder
from ..modules.utils import inverse_sigmoid

__all__ = ("RTDETRDecoderFineGrid",)


class BoxGridReadout(nn.Module):
    """Use four query-conditioned spatial distributions to refine the sides of a box."""

    def __init__(self, channels, hidden_dim, detail_dim):
        super().__init__()
        self.key = nn.Conv2d(channels, detail_dim, 1, bias=False)
        self.side_queries = nn.Linear(hidden_dim, 4 * detail_dim)
        self.detail_dim = detail_dim
        # Equal evidence at all positions gives exactly zero displacement, including at image borders.
        nn.init.zeros_(self.side_queries.weight)
        nn.init.zeros_(self.side_queries.bias)
        axis = torch.tensor([-10, -7, -5, -3, 0, 3, 5, 7, 10])
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid_tenths", torch.stack((x, y), -1).reshape(81, 2), persistent=False)

    def forward(self, feature, query, coarse):
        # The coarse prediction sets the search window. Existing box losses also optimize the coarse path.
        center, size = coarse.detach().float().split(2, -1)
        uv = center.unsqueeze(2) + size.unsqueeze(2) * (self.grid_tenths.float() / 10)
        grid = (2 * uv - 1).to(feature.dtype)
        patch = F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        # Project only Q x 81 sampled locations. Normalize channels within each sample (including DN slots).
        keys = self.key(patch).permute(0, 2, 3, 1)
        keys = F.layer_norm(keys, (self.detail_dim,))
        side_q = self.side_queries(query).reshape(*query.shape[:2], 4, self.detail_dim)
        logits = (side_q @ keys.transpose(-2, -1)) * self.detail_dim ** -0.5
        valid = ((uv >= 0) & (uv <= 1)).all(-1)
        logits = logits.float().masked_fill(~valid.unsqueeze(2), 0).reshape(*query.shape[:2], 4, 9, 9)

        # Integrate along each side, leaving five normal displacements relative to the coarse edge.
        left = logits[:, :, 0, 2:7, :5].logsumexp(-2)
        top = logits[:, :, 1, :5, 2:7].logsumexp(-1)
        right = logits[:, :, 2, 2:7, 4:].logsumexp(-2)
        bottom = logits[:, :, 3, 4:, 2:7].logsumexp(-1)
        mass = torch.stack((left, top, right, bottom), dim=-2).softmax(-1)
        # Bin centers are [-0.5, -0.2, 0, 0.2, 0.5] in units of the corresponding box side.
        return 0.5 * (mass[..., 4] - mass[..., 0]) + 0.2 * (mass[..., 3] - mass[..., 1])

    @staticmethod
    def apply_offsets(coarse, offsets, refine_mask=None):
        center, size = coarse.float().split(2, -1)
        near, far = offsets.split(2, -1)
        center = (center + size * (near + far) * 0.5).clamp(0, 1)
        size = (size * (1 + far - near)).clamp(1e-6, 1)
        refined = torch.cat((center, size), -1).to(coarse.dtype)
        return refined if refine_mask is None else torch.where(refine_mask, refined, coarse)


class RTDETRDecoderFineGrid(RTDETRDecoder):
    """Use F3–F5 for proposals and semantics, P2/P1 for D2/D3 box evidence."""

    def __init__(self, nc=80, ch=(256, 256, 256, 128, 64), hd=256, nq=300, ndp=4, nh=8,
                 ndl=3, options=None, **kwargs):
        if len(ch) != 5 or ndl != 3:
            raise ValueError("FineGrid expects [F3,F4,F5,P2,P1] and three decoder layers")
        super().__init__(nc, ch[:3], hd, nq, ndp, nh, ndl, **kwargs)
        options = dict(options or {})
        detail_dim = options.pop("detail_dim", 32)
        use_detail = options.pop("use_detail", True)
        detail_layers = options.pop("detail_layers", (2, 3))
        self.small_box_size = options.pop("small_box_size", None)
        self.score_mode = options.pop("score_mode", "adaptive")
        if options or detail_dim < 1 or self.score_mode not in ("native", "fixed", "adaptive"):
            raise ValueError("Invalid FineGrid options")
        if (not isinstance(detail_layers, (list, tuple)) or
                any(type(layer) is not int or layer not in (2, 3) for layer in detail_layers) or
                len(set(detail_layers)) != len(detail_layers)):
            raise ValueError("detail_layers must contain distinct decoder layer numbers from [2, 3]")
        if self.small_box_size is not None and (
                type(self.small_box_size) not in (int, float) or
                not math.isfinite(self.small_box_size) or self.small_box_size <= 0):
            raise ValueError("small_box_size must be a positive length in input pixels")
        # Keep D2 and D3 at their existing state-dict indices.
        self.readouts = nn.ModuleList(
            BoxGridReadout(c, hd, detail_dim) if layer in detail_layers else None
            for layer, c in enumerate(ch[3:], start=2)
        ) if use_detail else nn.ModuleList()
        if self.score_mode == "adaptive":
            self.score_gate = nn.Linear(hd, nc)
            nn.init.zeros_(self.score_gate.weight)
            nn.init.zeros_(self.score_gate.bias)

    def forward(self, x, batch=None):
        from ultralytics.models.utils.ops import get_cdn_group

        feats, shapes = self._get_encoder_input(x[:3])
        small_box_size = getattr(self, "small_box_size", None)
        max_box_area = None
        if small_box_size is not None:
            f3_height, f3_width = shapes[0]
            max_box_area = small_box_size ** 2 / (64 * f3_height * f3_width)  # F3 has stride 8.
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        query, ref_logits, enc_boxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        ref = ref_logits.sigmoid()
        boxes, scores = [], []
        previous_box = previous_scores = None
        for i, layer in enumerate(self.decoder.layers):
            query = layer(query, ref, feats, shapes, attn_mask=attn_mask, query_pos=self.query_pos_head(ref))
            delta = self.dec_bbox_head[i](query)
            coarse = (delta + inverse_sigmoid(ref)).sigmoid()
            reported = coarse
            if self.training and i > 0:
                # Native look-forward-twice supervision keeps a path to the preceding regression head.
                reported = (delta + inverse_sigmoid(previous_box)).sigmoid()
            refined = coarse
            readout = self.readouts[i - 1] if i > 0 and len(self.readouts) else None
            if readout is not None:
                offsets = readout(x[i + 2], query, coarse)
                refine_mask = None
                if max_box_area is not None:
                    refine_mask = coarse[..., 2:].detach().float().prod(-1, keepdim=True) < max_box_area
                refined = readout.apply_offsets(coarse, offsets, refine_mask)
                reported = readout.apply_offsets(reported, offsets, refine_mask) if self.training else refined

            logits = self.dec_score_head[i](query)
            if i == 2 and self.score_mode != "native":
                weight = self.score_gate(query).sigmoid() if self.score_mode == "adaptive" else 0.5
                logits = previous_scores + weight * (logits - previous_scores)
            if self.training or i == self.decoder.eval_idx:
                boxes.append(reported)
                scores.append(logits)
                if not self.training:
                    break
            previous_scores = logits
            previous_box = refined
            ref = refined.detach() if self.training else refined

        dec_boxes, dec_scores = torch.stack(boxes), torch.stack(scores)
        raw = dec_boxes, dec_scores, enc_boxes, enc_scores, dn_meta
        if self.training:
            return raw
        prediction = torch.cat((dec_boxes[0], dec_scores[0].sigmoid()), -1)
        return prediction if self.export else (prediction, raw)
