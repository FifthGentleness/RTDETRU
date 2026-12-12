"""Reallocate D3 cross-attention samples from F5 to F3 at a fixed per-head budget."""

import torch
from torch import nn

from ..modules.head import RTDETRDecoder
from ..modules.utils import multi_scale_deformable_attn_pytorch

__all__ = ("RTDETRDecoderD3Sampling",)


class D3SamplingAttention(nn.Module):
    """Keep the FSV7 projection layout, changing only which map the last F5 slots sample."""

    def __init__(self, original, points_per_level):
        super().__init__()
        self.points_per_level = tuple(points_per_level)
        self.n_heads = original.n_heads
        self.n_points = original.n_points
        self.d_model = original.d_model
        self.sampling_offsets = original.sampling_offsets
        self.attention_weights = original.attention_weights
        self.value_proj = original.value_proj
        self.output_proj = original.output_proj

        # Fresh models would otherwise sample duplicate radii on F3. Loading a checkpoint
        # replaces the entire bias, including the slots previously trained on F5.
        extra = self.points_per_level[0] - self.n_points
        with torch.no_grad():
            bias = self.sampling_offsets.bias.view(self.n_heads, 3, self.n_points, 2)
            bias[:, 2, self.points_per_level[2]:] = (bias[:, 0, :extra] + bias[:, 0, 1:extra + 1]) * 0.5

    def _split_by_level(self, tensor):
        # Keep offsets and their corresponding logits together. F4 retains all its slots.
        f3_count, _, f5_count = self.points_per_level
        sizes = (self.n_points, self.n_points, f5_count, f3_count - self.n_points)
        f3, f4, f5, extra = tensor.split(sizes, dim=3)
        return torch.cat((f3, extra), dim=3), f4, f5

    def forward(self, query, refer_bbox, value, value_shapes, value_mask=None):
        batch, queries = query.shape[:2]
        lengths = [height * width for height, width in value_shapes]
        if len(lengths) != 3 or sum(lengths) != value.shape[1]:
            raise ValueError("D3 sampling expects flattened F3, F4 and F5 features")
        value = self.value_proj(value)
        if value_mask is not None:
            value = value.masked_fill(value_mask[..., None], 0.0)
        values = value.view(batch, -1, self.n_heads, self.d_model // self.n_heads).split(lengths, dim=1)
        offsets = self.sampling_offsets(query).view(batch, queries, self.n_heads, -1, 2)
        logits = self.attention_weights(query).view(batch, queries, self.n_heads, -1)
        offsets = self._split_by_level(offsets)
        weights = self._split_by_level(logits.softmax(-1))

        references = refer_bbox.expand(-1, -1, 3, -1)
        if references.shape[-1] == 2:
            sizes_wh = torch.as_tensor(value_shapes, device=query.device, dtype=query.dtype).flip(-1)
        elif references.shape[-1] != 4:
            raise ValueError("Reference points must be xy or xywh")

        # The native sampler takes a uniform point count within a call. Each level
        # uses its own count here, with one shared softmax over all twelve points.
        outputs = []
        for level, shape in enumerate(value_shapes):
            reference = references[:, :, None, level, None, :]
            if reference.shape[-1] == 2:
                delta = offsets[level] / sizes_wh[level]
            else:
                # Preserve the pretrained four-point radial scale for all retained slots.
                delta = offsets[level] / self.n_points * reference[..., 2:] * 0.5
            locations = reference[..., :2] + delta
            outputs.append(multi_scale_deformable_attn_pytorch(
                values[level], [shape], locations.unsqueeze(3), weights[level].unsqueeze(3)
            ))
        return self.output_proj(outputs[0] + outputs[1] + outputs[2])


class RTDETRDecoderD3Sampling(RTDETRDecoder):
    """Use native D1/D2 and redistribute the twelve D3 samples over F3, F4 and F5."""

    def __init__(self, nc=80, ch=(256, 256, 256), hd=256, nq=300, ndp=4, nh=8, ndl=3,
                 points_per_level=(6, 4, 2), **kwargs):
        if len(ch) != 3 or ndl != 3 or ndp != 4:
            raise ValueError("D3 sampling requires three feature levels, three decoder layers and four base points")
        if (not isinstance(points_per_level, (list, tuple)) or len(points_per_level) != 3 or
                any(type(count) is not int or count <= 0 for count in points_per_level) or
                sum(points_per_level) != 3 * ndp or points_per_level[1] != ndp or points_per_level[0] < ndp):
            raise ValueError("D3 points must redistribute the 4/4/4 budget from F5 to F3, e.g. [6, 4, 2]")
        super().__init__(nc, ch, hd, nq, ndp, nh, ndl, **kwargs)
        if self.decoder.eval_idx != 2:
            raise ValueError("D3 sampling requires evaluation at the third decoder layer")
        if points_per_level[0] > ndp:
            layer = self.decoder.layers[2]
            layer.cross_attn = D3SamplingAttention(layer.cross_attn, points_per_level)
