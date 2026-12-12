"""Training-only local ownership, signed gap and relative class losses for RT-DETR.

Inputs refer to ONE image. Boxes are normalized cxcywh. Each detection dictionary
has one row per GT with keys boxes/logits/query_id; unmatched IDs are -1. GT rows
must be in the identical stable order in the cache and the student's targets.
"""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class _Options:
    radius: float = 16.
    min_distance: float = 2.
    small_size: float = 32.
    same_cell_weight: float = 2.
    teacher_iou: float = .5
    identity_margin: float = 0.
    phase_temperature: float = .15
    min_contrast: float = .15
    phase_target: str = 'teacher'
    gap_target: str = 'teacher'
    gap_advantage: float = .05
    gap_beta: float = .1
    cls_temperature: float = 2.
    d2_weight: float = .5
    include_cls: bool = False

    def __post_init__(self):
        positive = (self.radius, self.min_distance, self.small_size, self.same_cell_weight, self.phase_temperature,
                    self.gap_beta, self.cls_temperature)
        if any(not isfinite(v) or v <= 0 for v in positive) or self.radius < self.min_distance:
            raise ValueError("Expected positive finite temperatures, weights and sizes and radius >= min_distance")
        if any(not 0 <= v <= 1 for v in (self.teacher_iou, self.identity_margin, self.min_contrast)):
            raise ValueError("teacher_iou, identity_margin and min_contrast must be in [0,1]")
        if any(not isfinite(v) or v < 0 for v in (self.d2_weight, self.gap_advantage)):
            raise ValueError("d2_weight and gap_advantage must be nonnegative")
        if self.phase_target not in ('teacher', 'gt', 'gt_filtered', 'shuffle'):
            raise ValueError("Unsupported phase_target")
        if self.gap_target not in ('teacher', 'gt', 'gt_filtered', 'teacher_all'):
            raise ValueError("Unsupported gap_target")


class PhaseReadout(nn.Module):
    """Read four stride-4 positions per stride-8 cell, in the project's SPD order."""

    def __init__(self, in_channels=256, dim=32):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, 4 * dim, 1, bias=False)

    def forward(self, f3):
        z = self.proj(f3)
        b, c, h, w = z.shape
        # Phase blocks 0,1,2,3 are (row,col) = (0,0),(1,0),(0,1),(1,1).
        return z.reshape(b, 2, 2, c // 4, h, w).permute(0, 3, 4, 2, 5, 1).reshape(b, c // 4, 2 * h, 2 * w)


def _nearest_pairs(gt, imgsz, opt):
    if len(gt) < 2:
        return gt.new_empty((0, 2), dtype=torch.long)
    centers = gt[:, :2] * imgsz
    distance = (centers[:, None] - centers[None]).abs().amax(-1)
    # A small tolerance avoids losing exact 2 px or 16 px distances after normalization.
    eps = imgsz * torch.finfo(gt.dtype).eps
    distance.masked_fill_(distance < opt.min_distance - eps, float('inf'))
    dist, target = distance.min(1)  # first row breaks ties
    keep = ((gt[:, 2:] * imgsz).prod(1) < opt.small_size ** 2) & (dist <= opt.radius + eps)
    src = torch.arange(len(gt), device=gt.device)
    pairs = torch.stack((torch.minimum(src, target), torch.maximum(src, target)), 1)
    return torch.unique(pairs[keep], dim=0)


def _point_ids(gt, pairs, side, ignore_boxes):
    """Union of both 6x6 windows; encode valid fine-grid points by flat index, pad with -1."""
    endpoints = gt[pairs]
    base = (endpoints[..., :2] * (side // 2)).floor().long() * 2
    y, x = torch.meshgrid(*([torch.arange(-2, 4, device=gt.device)] * 2), indexing='ij')
    grid = (base[:, :, None] + torch.stack((x, y), -1).reshape(36, 2)).flatten(1, 2)
    valid = ((grid >= 0) & (grid < side)).all(-1)
    diff = grid[:, 36:] - base[:, :1]
    valid[:, 36:] &= ~((diff >= -2) & (diff <= 3)).all(-1)
    xy = (grid + .5) / side
    delta = (xy[:, :, None] - endpoints[:, None, :, :2]).abs()
    valid &= (delta <= .75 * endpoints[:, None, :, 2:]).all(-1).any(-1)

    # A point is invalid when covered by more boxes than its own endpoints.
    # Chunking the occupancy count avoids a [num_pairs,72,num_gt,2] dense tensor.
    boxes = gt if ignore_boxes is None else torch.cat((gt, ignore_boxes.to(gt)), 0)
    own = (delta <= .5 * endpoints[:, None, :, 2:]).all(-1).sum(-1)
    selected = xy[valid]
    counts = []
    for pts in selected.split(1024):
        inside = (pts[:, None] - boxes[None, :, :2]).abs() <= .5 * boxes[None, :, 2:]
        counts.append(inside.all(-1).sum(-1))
    selected_mask = torch.zeros_like(valid)
    selected_mask[valid] = torch.cat(counts) == own[valid]
    return (grid[..., 1] * side + grid[..., 0]).masked_fill(~selected_mask, -1)


def _coordinates(indices, side):
    ids = indices.clamp_min(0)
    return (torch.stack((ids % side, ids // side), -1) + .5) / side


def _ownership(feature, gt, pairs, ids, side, temperature):
    """Sample the two anchors and valid local points in the model's own channel space."""
    valid = ids >= 0
    xy = torch.cat((gt[:, :2], _coordinates(ids[valid], side)), 0)
    grid = xy.mul(2).sub(1).reshape(1, 1, -1, 2)
    samples = F.grid_sample(feature.float()[None], grid, mode='bilinear', align_corners=False)[0, :, 0].T
    lengths = samples.norm(dim=-1)
    unit = samples / lengths.clamp_min(1e-6)[:, None]
    i, j = pairs.T
    relative = unit[i] - unit[j]
    logits = gt.new_zeros(ids.shape)
    edge = torch.where(valid)[0]
    logits[valid] = (unit[len(gt):] * relative[edge]).sum(-1) / temperature
    good = lengths > 1e-6
    mask = torch.zeros_like(valid)
    mask[valid] = good[len(gt):]
    return logits, mask & (good[i] & good[j])[:, None]


@torch.no_grad()
def neighbor_teacher_targets(feature, gt_boxes, gt_labels, teacher, *, imgsz=640, ignore_boxes=None, **kwargs):
    """Build a flat, per-image offline cache. Pass feature=None for response-only runs."""
    opt = _Options(**kwargs)
    if imgsz <= 0 or imgsz % 8:
        raise ValueError("imgsz must be a positive multiple of eight")
    gt = gt_boxes.float()
    if gt.shape != (len(gt_labels), 4) or teacher['query_id'].shape != (len(gt),):
        raise ValueError("Expected one aligned teacher row per GT")
    pairs = _nearest_pairs(gt, imgsz, opt)
    result = {'neighbor_pairs': pairs}
    if feature is None:
        return result
    if feature.ndim != 3:
        raise ValueError("Expected a single CHW teacher feature map")
    side = imgsz // 4
    ids = _point_ids(gt, pairs, side, ignore_boxes)
    # Preserve the geometric footprint independently of the teacher. This keeps
    # the all-GT ablation free of reliability filters and permits cache reuse.
    if len(pairs) == 0:
        probability = gt.new_zeros(ids.shape)
        valid = ids >= 0
    else:
        logits, valid = _ownership(feature.detach().to(gt.device), gt, pairs, ids, side, opt.phase_temperature)
        probability = logits.sigmoid()
    result.update(neighbor_points=ids, neighbor_prob=probability, neighbor_valid=valid)
    return result


def _teacher_quality(gt, labels, teacher, opt):
    boxes = teacher['boxes'].detach().float()
    wh = boxes[:, 2:] / 2
    gwh = gt[:, 2:] / 2
    left, right = boxes[:, :2] - wh, boxes[:, :2] + wh
    lo, hi = gt[:, :2] - gwh, gt[:, :2] + gwh
    if opt.identity_margin:
        left, right, wh = left[:, None], right[:, None], wh[:, None]
    intersection = (torch.minimum(right, hi) - torch.maximum(left, lo)).clamp_min(0).prod(-1)
    iou = intersection / (4 * (wh.prod(-1) + gwh.prod(-1)) - intersection).clamp_min(1e-12)
    quality = iou.diagonal().clone() if opt.identity_margin else iou
    reliable = (teacher['query_id'] >= 0) & (teacher['logits'].detach().argmax(-1) == labels)
    reliable &= quality >= opt.teacher_iou
    if opt.identity_margin and len(gt) > 1:
        reliable &= quality >= iou.fill_diagonal_(0).amax(1) + opt.identity_margin
    return quality, reliable


def _weighted(loss, weight):
    return (loss * weight).sum() / weight.sum().clamp_min(1e-8)


def _bernoulli_kl(logits, probability):
    """Stable KL with finite values including p=0 and p=1."""
    return (F.binary_cross_entropy_with_logits(logits, probability, reduction='none') -
            F.binary_cross_entropy(probability, probability, reduction='none')).clamp_min(0)


def _phase_loss(phase, gt, pairs, ids, probability, side, weight, reliable, opt):
    if phase.ndim != 3 or phase.shape[-2:] != (side, side):
        raise ValueError("Expected CHW phase readout at student stride 4")
    if ids.shape != (len(pairs), 72) or ids.shape != probability.shape:
        raise ValueError("Phase cache dimensions disagree with neighbor pairs")
    if len(pairs) == 0:
        return phase.sum() * 0., pairs.new_zeros(())
    temp = opt.phase_temperature
    logits, valid = _ownership(phase, gt, pairs, ids, side, temp)
    active = valid.sum(1) >= 4
    if opt.phase_target != 'gt':
        spread = probability.masked_fill(~valid, -1.).amax(1) - probability.masked_fill(~valid, 2.).amin(1)
        active &= reliable & (spread >= opt.min_contrast)
    if opt.phase_target in ('gt', 'gt_filtered'):
        centers = gt[pairs, :2]
        delta = _coordinates(ids, side)[:, :, None] - centers[:, None]
        d0, d1 = delta.norm(dim=-1).unbind(-1)
        norm = (centers[:, 0] - centers[:, 1]).norm(dim=-1).clamp_min(1e-8)
        probability = ((d1 - d0) / (norm[:, None] * temp)).sigmoid()
    elif opt.phase_target == 'shuffle':
        # Only shuffle the valid points of each pair. Preserve the training RNG stream.
        generator = torch.Generator(device=ids.device).manual_seed(1234)
        keys = torch.rand(probability.shape, generator=generator, device=ids.device)
        order = keys.masked_fill(~valid, 2.).argsort(1)
        rank = (valid.long().cumsum(1) - 1).clamp_min(0)
        probability = probability.gather(1, order.gather(1, rank))
    loss = (_bernoulli_kl(logits, probability) * valid).sum(1) / valid.sum(1).clamp_min(1)
    return _weighted(loss, weight * active), active.sum()


def _signed_gaps(boxes, gt, pairs, imgsz):
    """Use GT orientation even if the student reverses its two predictions."""
    i, j = pairs.T
    direction = gt[j, :2] - gt[i, :2]
    axis = direction.abs().argmax(-1)
    sign = (gt[j, axis] - gt[i, axis]).sign()
    scale = (.5 * (gt[i, axis + 2] + gt[j, axis + 2])).clamp_min(4 / imgsz)
    distance = (boxes[j, axis] - boxes[i, axis]) * sign
    return (distance - .5 * (boxes[i, axis + 2] + boxes[j, axis + 2])) / scale


def _gap_loss(gt, pairs, student, teacher, imgsz, weight, reliable, opt):
    s = _signed_gaps(student['boxes'].float(), gt, pairs, imgsz)
    t = _signed_gaps(teacher['boxes'].detach().float(), gt, pairs, imgsz)
    reference = _signed_gaps(gt, gt, pairs, imgsz)
    active = (student['query_id'][pairs] >= 0).all(1)
    if opt.gap_target != 'gt':
        active &= reliable
    if opt.gap_target in ('teacher', 'gt_filtered'):
        active &= (s.detach() - reference).abs() - (t - reference).abs() > opt.gap_advantage
    target = reference if opt.gap_target in ('gt', 'gt_filtered') else t
    loss = F.smooth_l1_loss(s, target, beta=opt.gap_beta, reduction='none')
    return _weighted(loss, weight * active), active.sum()


def _relative_class(student, teacher, labels, quality, reliable, temp):
    def differences(logits):
        return logits - logits.gather(1, labels[:, None])

    s = differences(student['logits'].float())
    t = differences(teacher['logits'].detach().float())
    true = F.one_hot(labels, num_classes=s.shape[-1]).bool()
    active = reliable & (student['query_id'] >= 0)
    active &= t.masked_fill(true, -torch.inf).amax(1) < s.detach().masked_fill(true, -torch.inf).amax(1)
    loss = _bernoulli_kl(s / temp, (t / temp).sigmoid()).masked_fill(true, 0.)
    loss = loss.sum(1) * temp ** 2 / max(s.shape[1] - 1, 1)
    return _weighted(loss, quality * active), active.sum()


def neighbor_loss(phase, gt_boxes, gt_labels, student, teacher, cache, *, d2=None, imgsz=640, stats=None, **kwargs):
    """Return three unscaled per-image losses. stats, if given, records active terms."""
    opt = _Options(**kwargs)
    gt = gt_boxes.detach().float()
    labels = gt_labels.flatten().long()
    if imgsz <= 0 or imgsz % 8:
        raise ValueError("imgsz must be a positive multiple of eight")
    pairs = cache['neighbor_pairs'].to(device=gt.device, dtype=torch.long)
    if pairs.ndim != 2 or pairs.shape[-1] != 2 or gt.shape != (len(labels), 4):
        raise ValueError("Expected [E,2] neighbor indices and [N,4] ground truths")
    with torch.autocast(device_type=gt.device.type, enabled=False):
        quality, reliable = _teacher_quality(gt, labels, teacher, opt)
        pair_ok = reliable[pairs].all(1)
        i, j = pairs.T
        cells = (gt[:, :2] * (imgsz // 8)).floor()
        same = (cells[i] == cells[j]).all(1)
        degree = torch.bincount(pairs.flatten(), minlength=len(gt)).float()
        weight = (1. + same.float() * (opt.same_cell_weight - 1.)) / (degree[i] * degree[j]).sqrt()
        gap, n_gap = _gap_loss(gt, pairs, student, teacher, imgsz, weight, pair_ok, opt)
        zero = pairs.new_zeros(())
        local, n_phase = gap * 0., zero
        if phase is not None:
            if 'neighbor_points' not in cache or 'neighbor_prob' not in cache:
                raise ValueError("Missing teacher phase targets. Regenerate the cache with stride-4 features.")
            ids = cache['neighbor_points'].to(device=gt.device, dtype=torch.long)
            if opt.phase_target != 'gt' and 'neighbor_valid' in cache:
                ids = ids.masked_fill(~cache['neighbor_valid'].to(device=gt.device, dtype=torch.bool), -1)
            probability = cache['neighbor_prob'].detach().to(gt)
            local, n_phase = _phase_loss(phase.float(), gt, pairs, ids, probability, imgsz // 4, weight, pair_ok, opt)
        cls, n_cls = student['logits'].float().sum() * 0., zero
        if d2 is not None or opt.include_cls:
            cls, n_cls = _relative_class(student, teacher, labels, quality, reliable, opt.cls_temperature)
            if d2 is not None and opt.d2_weight:
                same_query = student['query_id'] == d2['query_id']
                aux, n_aux = _relative_class(d2, teacher, labels, quality, reliable & same_query, opt.cls_temperature)
                cls = cls + opt.d2_weight * aux
                n_cls = n_cls + n_aux
        if stats is not None:
            stats.update(loss_kd_phase=n_phase, loss_kd_gap=n_gap, loss_kd_cls=n_cls)
        return {'loss_kd_phase': local, 'loss_kd_gap': gap, 'loss_kd_cls': cls}
