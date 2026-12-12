"""Route B. Cross-resolution foreground spatial distributions and matched responses."""

import math

import torch
import torch.nn.functional as F


def _local_logits(feature, boxes, grid, context, spatial_temperature):
    """Sample the same normalized GT windows at both resolutions, without channel-wise alignment."""
    if grid < 2 or not isinstance(grid, int) or not (context > 0 and spatial_temperature > 0):
        raise ValueError("Expected grid >= 2 and positive context and spatial_temperature")
    if not len(boxes):
        return feature.new_empty((0, grid * grid), dtype=torch.float32)
    axis = (torch.arange(grid, device=boxes.device, dtype=torch.float32) + .5) / grid - .5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((x, y), -1).reshape(1, grid * grid, 2)
    points = boxes[:, None, :2] + boxes[:, None, 2:] * offsets * context
    # First reduce to an energy map, avoiding a [C, num_gt, grid^2] temporary.
    energy = feature.float().square().mean(0, keepdim=True).add(1e-8).sqrt()
    values = F.grid_sample(energy[None], (2 * points - 1)[None], padding_mode="border",
                           align_corners=False)[0, 0]
    centered = values - values.mean(1, keepdim=True)
    return centered / (centered.square().mean(1, keepdim=True) + 1e-6).sqrt() / spatial_temperature


@torch.no_grad()
def spatial_targets(features, boxes, *, grid=5, context=1.5, spatial_temperature=1., **_):
    return {f"spatial_{key}": _local_logits(features[key], boxes, grid, context, spatial_temperature).softmax(1)
            for key in ("p2", "f3")}


def _iou(a, b):
    ac, ar = a[:, :2], a[:, 2:] * .5
    bc, br = b[:, :2], b[:, 2:] * .5
    inter = (torch.minimum(ac + ar, bc + br) - torch.maximum(ac - ar, bc - br)).clamp_min(0).prod(1)
    union = (4 * (ar.prod(1) + br.prod(1)) - inter).clamp_min(1e-12)
    outer = (torch.maximum(ac + ar, bc + br) - torch.minimum(ac - ar, bc - br)).prod(1).clamp_min(1e-12)
    return inter / union, inter / union - (outer - union).clamp_min(0) / outer


def spatial_loss(features, boxes, labels, student, teacher, cache, *, grid=5, context=1.5,
                 spatial_temperature=1., temperature=2., min_iou=.5, box_advantage=.05, stats=None):
    if not all(math.isfinite(x) for x in (temperature, min_iou, box_advantage, context, spatial_temperature)):
        raise ValueError("Non-finite route B hyperparameter")
    if not 0 <= min_iou <= 1 or not 0 <= box_advantage <= 1 or temperature <= 0:
        raise ValueError("Invalid IoU, advantage or response temperature")
    gt = boxes.float()
    t_boxes, s_boxes = teacher["boxes"].detach().float(), student["boxes"].float()
    t_logits = teacher["logits"].detach().float()
    quality = _iou(t_boxes, gt)[0]
    trusted = (teacher["query_id"] >= 0) & (quality >= min_iou) & (t_logits.argmax(-1) == labels)
    valid = trusted & (student["query_id"] >= 0)
    better = valid & (quality > _iou(s_boxes.detach(), gt)[0] + box_advantage)
    losses = {}

    def reduce(name, values, mask):
        key = "loss_kd_" + name
        weight = quality * mask.float()
        losses[key] = (values * weight).sum() / weight.sum().clamp_min(1e-8)
        if stats is not None:
            stats[key] = (weight > 0).sum()

    # A GT can still supervise features when it has no student query.
    for key in ("p2", "f3"):
        x = _local_logits(features[key], gt, grid, context, spatial_temperature)
        target = cache["spatial_" + key].detach().float()
        if x.shape != target.shape:
            raise ValueError("Cached spatial distribution differs from current GT or grid")
        kl = F.kl_div(x.log_softmax(1), target, reduction="none").sum(1)
        reduce(key, kl.clamp_min(0) * spatial_temperature ** 2, trusted)
    s, t = student["logits"].float() / temperature, t_logits / temperature
    kl = F.softplus(s) - F.softplus(t) - t.sigmoid() * (s - t)
    reduce("cls", kl.clamp_min(0).mean(1) * temperature ** 2, valid)
    reduce("box", 5 * (s_boxes - t_boxes).abs().sum(1) + 2 * (1 - _iou(s_boxes, t_boxes)[1]), better)
    return losses
