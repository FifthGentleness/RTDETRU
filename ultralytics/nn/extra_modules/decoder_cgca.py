# Ultralytics YOLO, AGPL-3.0 license
"""D2 class-guided cross-attention for D3 classification, with optional inference-only CPF."""

from math import isclose

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.head import RTDETRDecoder
from ..modules.utils import inverse_sigmoid

__all__ = ("RTDETRDecoderCGCA",)


class ClassGuidedCrossAttention(nn.Module):
    """Reweight D3's existing samples for classification without changing its box features."""

    def __init__(self, attention, nc, class_embed_dim, query_proj_dim, topk_classes,
                 uncertainty_gate, detach_class_probability):
        super().__init__()
        if topk_classes not in (0, 1, 2) or nc < max(topk_classes, 2 if uncertainty_gate else 0):
            raise ValueError("CGCA needs enough classes for the selected top-k and runner-up gate")
        self.topk_classes = topk_classes
        self.uncertainty_gate = uncertainty_gate
        self.detach_class_probability = detach_class_probability
        dim = attention.d_model
        self.query_proj = nn.Linear(dim, query_proj_dim)
        self.class_embed = nn.Embedding(nc, class_embed_dim) if topk_classes else None
        width = query_proj_dim + (class_embed_dim if topk_classes else 0)
        outputs = attention.n_heads * attention.n_levels * attention.n_points
        self.bias_mlp = nn.Sequential(nn.Linear(width, query_proj_dim), nn.SiLU(), nn.Linear(query_proj_dim, outputs))
        # Zero correction at initialization. A nonzero output projection lets the last MLP layer learn immediately.
        nn.init.zeros_(self.bias_mlp[-1].weight)
        nn.init.zeros_(self.bias_mlp[-1].bias)
        self.residual_proj = nn.Linear(dim, dim, bias=False)

    def _bias(self, query, d2_logits):
        features = self.query_proj(query)
        k = 2 if self.uncertainty_gate else self.topk_classes
        if k:
            scores = d2_logits.detach() if self.detach_class_probability else d2_logits
            probs, indices = scores.sigmoid().topk(k, dim=-1)
        if self.topk_classes:
            evidence = self.class_embed(indices[..., 0])
            if self.topk_classes == 2:
                evidence = evidence - self.class_embed(indices[..., 1])
            features = torch.cat((features, evidence), dim=-1)
        bias = self.bias_mlp(features)
        return bias * probs[..., 1:2] if self.uncertainty_gate else bias

    def forward(self, attention, query, boxes, memory, shapes, d2_logits):
        """Sample once per level. Only the class residual uses the second attention distribution."""
        batch, count, dim = query.shape
        heads, points, levels = attention.n_heads, attention.n_points, attention.n_levels
        offsets = attention.sampling_offsets(query).view(batch, count, heads, levels, points, 2)
        ref = boxes[:, :, None, None, None, :]
        locations = ref[..., :2] + offsets / points * ref[..., 2:] * 0.5
        grids = 2 * locations - 1
        values = attention.value_proj(memory).split([h * w for h, w in shapes], dim=1)
        samples = []
        for level, ((h, w), value) in enumerate(zip(shapes, values)):
            value = value.transpose(1, 2).reshape(batch * heads, dim // heads, h, w)
            grid = grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
            samples.append(F.grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=False))
        samples = torch.cat(samples, dim=-1)  # [B*heads, head_dim, queries, levels*points]
        logits = attention.attention_weights(query).view(batch, count, heads, levels * points)
        guided = logits + self._bias(query, d2_logits).view_as(logits)

        def aggregate(weights):
            weights = weights.transpose(1, 2).reshape(batch * heads, 1, count, levels * points)
            return (samples * weights).sum(-1).view(batch, dim, count).transpose(1, 2).contiguous()

        original = logits.softmax(-1)
        shared = attention.output_proj(aggregate(original))
        delta = self.residual_proj(aggregate(guided.softmax(-1) - original))
        return shared, delta


class RTDETRDecoderCGCA(RTDETRDecoder):
    """Keep native decoder parameter names, matching queries, DN masks and auxiliary losses."""

    def __init__(self, *args, cgca=True, cpf=True, d2_weight=0.6, d3_weight=0.4,
                 class_embed_dim=32, query_proj_dim=64, topk_classes=2, uncertainty_gate=True,
                 detach_class_probability=True, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_decoder_layers != 3 or self.decoder.eval_idx != 2:
            raise ValueError("CGCA requires three decoder layers with D3 as the output")
        if not all(isinstance(x, bool) for x in (cgca, cpf, uncertainty_gate, detach_class_probability)):
            raise ValueError("CGCA and CPF switches must be booleans")
        if not (0 <= d2_weight <= 1 and 0 <= d3_weight <= 1 and isclose(d2_weight + d3_weight, 1., abs_tol=1e-6)):
            raise ValueError("CPF probabilities require nonnegative weights summing to one")
        self.cpf = cpf
        self.d2_weight, self.d3_weight = d2_weight, d3_weight
        self.cgca = ClassGuidedCrossAttention(
            self.decoder.layers[2].cross_attn, self.nc, class_embed_dim, query_proj_dim,
            topk_classes, uncertainty_gate, detach_class_probability) if cgca else None

    def _d3(self, embed, ref, memory, shapes, mask, pos, d2_logits):
        layer = self.decoder.layers[2]
        q = (embed + pos).transpose(0, 1)
        update = layer.self_attn(q, q, embed.transpose(0, 1), attn_mask=mask)[0].transpose(0, 1)
        embed = layer.norm1(embed + layer.dropout1(update))
        shared, delta = self.cgca(layer.cross_attn, embed + pos, ref, memory, shapes, d2_logits)
        output = layer.forward_ffn(layer.norm2(embed + layer.dropout2(shared)))
        return output, output + delta

    def forward(self, x, batch=None):
        from ultralytics.models.utils.ops import get_cdn_group

        if self.cgca is None and (self.training or not self.cpf):
            return super().forward(x, batch)

        memory, shapes = self._get_encoder_input(x)
        dn_embed, dn_box, mask, dn_meta = get_cdn_group(
            batch, self.nc, self.num_queries, self.denoising_class_embed.weight, self.num_denoising,
            self.label_noise_ratio, self.box_noise_scale, self.training)
        embed, ref, enc_boxes, enc_scores = self._get_decoder_input(memory, shapes, dn_embed, dn_box)
        ref = ref.sigmoid()
        boxes, scores = [], []
        previous = None
        for i, layer in enumerate(self.decoder.layers):
            pos = self.query_pos_head(ref)
            if i == 2 and self.cgca is not None:
                embed, cls_embed = self._d3(embed, ref, memory, shapes, mask, pos, scores[-1])
            else:
                embed = layer(embed, ref, memory, shapes, attn_mask=mask, query_pos=pos)
                cls_embed = embed
            if self.training or i > 0:
                scores.append(self.dec_score_head[i](cls_embed))
            offsets = self.dec_bbox_head[i](embed)
            refined = (offsets + inverse_sigmoid(ref)).sigmoid()
            # As in the native decoder, auxiliary box loss reaches the previous refinement,
            # while the next layer's sampling reference is detached during training.
            if self.training:
                boxes.append((offsets + inverse_sigmoid(previous)).sigmoid() if i else refined)
                previous = refined
            ref = refined.detach() if self.training else refined

        if self.training:
            return torch.stack(boxes), torch.stack(scores), enc_boxes, enc_scores, dn_meta

        probabilities = scores[-1].sigmoid()
        if self.cpf:
            probabilities = self.d2_weight * scores[-2].sigmoid() + self.d3_weight * probabilities
        predictions = torch.cat((ref, probabilities), dim=-1)
        # The validator expects raw D3 logits for its loss, even when CPF is enabled.
        raw = ref.unsqueeze(0), scores[-1].unsqueeze(0), enc_boxes, enc_scores, dn_meta
        return predictions if self.export else (predictions, raw)
