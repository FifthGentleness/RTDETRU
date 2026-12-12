# Ultralytics YOLO, AGPL-3.0 license
"""Route C: GT-aligned auxiliary RT-DETR queries and pairwise region distillation.

The regular detection forward (including denoising and Top-K) is untouched.
Queries from each image get their own decoder invocation, without padding.
"""

import math
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F

from ultralytics.nn.modules.utils import inverse_sigmoid


@contextmanager
def capture_projected(head):
    """Tap the native input projections once. Recomputing them would update student BN twice."""
    projected = []
    with ExitStack() as stack:
        for module in head.input_proj:
            stack.enter_context(module.register_forward_hook(lambda _, inputs, output: projected.append(output)))
        yield projected
        if len(projected) != len(head.input_proj):
            raise RuntimeError("Expected one RT-DETR forward inside capture_projected().")


def _reference_data(gt_boxes, max_gt, jitter):
    """Order each GT deterministically and retain a spatially distributed subset on dense images."""
    if isinstance(max_gt, bool) or not isinstance(max_gt, int) or max_gt < 1:
        raise ValueError("max_gt must be a positive integer.")
    if not 0 <= jitter <= 0.5:
        raise ValueError("jitter must be between 0 and 0.5.")
    boxes = gt_boxes.detach().float()
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Expected normalized GT boxes [N,4] in cxcywh format.")
    if not ((boxes >= 0) & (boxes <= 1)).all() or (boxes[:, 2:] <= 0).any():
        raise ValueError("Shared reference boxes must be finite, normalized and have positive sizes.")

    order = torch.arange(len(boxes), device=boxes.device)
    for column in (3, 2, 0, 1):  # stable lexicographic order: y, x, w, h
        order = order[torch.argsort(boxes[order, column], stable=True)]
    if len(order) > max_gt:
        take = torch.arange(max_gt, device=boxes.device)
        order = order[((2 * take + 1) * len(order)) // (2 * max_gt)]

    selected = boxes[order]
    if not jitter:
        return selected, order, selected
    centers, sizes = selected[:, :2], selected[:, 2:]
    step = jitter * sizes
    # Some YOLO annotations touch or slightly cross the image boundary.
    low = torch.clamp(centers - step, min=sizes * 0.5, max=1 - sizes * 0.5)
    high = torch.clamp(centers + step, min=sizes * 0.5, max=1 - sizes * 0.5)
    refs = torch.stack((selected, torch.cat((low, sizes), 1), torch.cat((high, sizes), 1)), 1)
    return refs.reshape(-1, 4), order, selected


def shared_references(gt_boxes, *, max_gt=64, jitter=0.25):
    """Return [Q,4] anchors for external teachers, grouped as GT, upper-left, lower-right.

    Coords are normalized cxcywh on the exact cached view. With jitter=0 only GT is used.
    """
    return _reference_data(gt_boxes, max_gt, jitter)[0]


def region_relations(projected, selected_gt):
    """Return two [M,M] cosine affinity matrices from 3x3 mean-pooled f3/f4 GT regions.

    Input levels are single-image tensors [1,C,H,W] at strides 8 and 16. Teacher
    and student may have different feature resolutions and channel counts.
    """
    if len(projected) < 2 or any(x.ndim != 4 or x.shape[0] != 1 for x in projected[:2]):
        raise ValueError("Region relations require one image of projected f3 and f4.")
    if not len(selected_gt):
        return projected[0].new_empty((2, 0, 0), dtype=torch.float32)
    g = selected_gt.detach().to(device=projected[0].device, dtype=torch.float32)
    axis = g.new_tensor([-1 / 3, 0., 1 / 3])
    offsets = torch.cartesian_prod(axis, axis)
    grid = g[:, None, :2] + offsets * g[:, None, 2:]
    grid = grid.unsqueeze(0) * 2 - 1
    result = []
    for feat in projected[:2]:
        values = F.grid_sample(feat.float(), grid, padding_mode="border", align_corners=False)
        pooled = F.normalize(values[0].mean(-1).T, dim=1, eps=1e-6)
        result.append(pooled @ pooled.T)
    return torch.stack(result)


def _decode(head, levels, refs):
    """Seed content from the model's own f3 at each reference center, then decode separately."""
    shapes = [list(f.shape[-2:]) for f in levels]
    memory = torch.cat([f.flatten(2).transpose(1, 2) for f in levels], 1)
    grid = refs[None, :, None, :2] * 2 - 1
    seeds = F.grid_sample(levels[0].float(), grid, padding_mode="border", align_corners=False)
    content = head.enc_output(seeds.squeeze(-1).transpose(1, 2).to(memory.dtype))
    boxes, logits = head.decoder(content, inverse_sigmoid(refs).unsqueeze(0).to(memory.dtype),
                                memory, shapes, head.dec_bbox_head, head.dec_score_head,
                                head.query_pos_head)
    return boxes[-1, 0].float(), logits[-1, 0].float()


def _image_levels(head, projected, image_index):
    if len(projected) != head.nl or len(projected) < 2:
        raise ValueError("Missing RT-DETR projected levels for shared-query distillation.")
    if image_index < 0 or image_index >= projected[0].shape[0]:
        raise IndexError("Invalid image index for shared-query distillation.")
    return [x[image_index:image_index + 1] for x in projected]


@torch.no_grad()
def shared_teacher_targets(head, projected, gt_boxes, gt_labels, *, image_index=0, max_gt=64, jitter=0.25):
    """Create the flat per-view cache using a frozen native RT-DETR teacher in eval mode."""
    if head.training:
        raise ValueError("Call eval() on the teacher before creating shared-query targets.")
    levels = _image_levels(head, projected, image_index)
    if gt_labels.numel() != len(gt_boxes):
        raise ValueError("Expected one label per GT box.")
    refs, _, selected = _reference_data(gt_boxes.to(levels[0].device), max_gt, jitter)
    if len(refs):
        boxes, logits = _decode(head, levels, refs)
    else:
        boxes, logits = refs.clone(), refs.new_empty((0, head.nc))
    return {"shared_refs": refs, "shared_boxes": boxes, "shared_logits": logits,
            "shared_relations": region_relations(levels, selected).float()}


def _overlap(a, b):
    """Aligned IoU and GIoU with a denominator floor for tiny normalized boxes."""
    ac, az = a.chunk(2, -1)
    bc, bz = b.chunk(2, -1)
    a0, a1, b0, b1 = ac - az / 2, ac + az / 2, bc - bz / 2, bc + bz / 2
    intersect = (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp_min(0).prod(-1)
    union = ((a1 - a0).prod(-1) + (b1 - b0).prod(-1) - intersect).clamp_min(1e-12)
    hull = (torch.maximum(a1, b1) - torch.minimum(a0, b0)).prod(-1).clamp_min(1e-12)
    iou = intersect / union
    return iou, iou - (hull - union).clamp_min(0) / hull


def shared_query_loss(head, projected, gt_boxes, gt_labels, teacher, *, image_index=0, max_gt=64,
                      jitter=0.25, temperature=2.0, min_iou=0.5, stats=None):
    """Compute per-image losses. Optional stats count valid responses and unordered GT pairs."""
    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= min_iou <= 1:
        raise ValueError("temperature must be positive and finite, min_iou must be in [0,1].")
    levels = _image_levels(head, projected, image_index)
    device = levels[0].device
    refs, order, selected = _reference_data(gt_boxes.to(device), max_gt, jitter)
    if gt_labels.numel() != len(gt_boxes):
        raise ValueError("Expected one label per GT box.")
    labels = gt_labels.to(device).reshape(-1)[order]
    q, m = len(refs), len(selected)

    def target(key, shape):
        data = torch.as_tensor(teacher[key], device=device).detach().float()
        if data.shape != shape or not data.isfinite().all():
            raise ValueError(f"Invalid {key}: expected finite tensor {shape}.")
        return data

    if not torch.allclose(refs, target("shared_refs", (q, 4)), atol=1e-6, rtol=1e-5):
        raise ValueError("Cached shared_refs do not match this view, GT or jitter configuration.")
    t_boxes = target("shared_boxes", (q, 4))
    t_logits = target("shared_logits", (q, head.nc))
    t_rel = target("shared_relations", (2, m, m))
    if stats is not None:
        stats.update(loss_kd_query_cls=order.new_zeros(()), loss_kd_query_box=order.new_zeros(()),
                     loss_kd_region=order.new_tensor(m * (m - 1) // 2))
    if not m:
        zero = levels[0].float().sum() * 0.
        return dict(loss_kd_query_cls=zero, loss_kd_query_box=zero, loss_kd_region=zero)

    # Gate only decoded responses. Relations already compare GT-anchored foreground regions.
    s_boxes, s_logits = _decode(head, levels, refs)
    repeat = q // m
    quality, _ = _overlap(t_boxes, selected.repeat_interleave(repeat, 0))
    valid = (t_logits.argmax(1) == labels.repeat_interleave(repeat)) & (quality >= min_iou)
    weights = quality * valid.float()
    if stats is not None:
        count = (weights > 0).sum()
        stats.update(loss_kd_query_cls=count, loss_kd_query_box=count)
    weights = weights / weights.sum().clamp_min(1e-6)

    s, t = s_logits / temperature, t_logits / temperature
    # Bernoulli KL for independent sigmoid scores, with stable log partition functions.
    kl = (F.softplus(s) - F.softplus(t) - t.sigmoid() * (s - t)).clamp_min(0)
    cls = (weights * kl.mean(1)).sum() * temperature ** 2
    _, giou = _overlap(s_boxes, t_boxes)
    box = (weights * (5 * (s_boxes - t_boxes).abs().sum(1) + 2 * (1 - giou))).sum()

    error = (region_relations(levels, selected) - t_rel).square()
    off_diag = ~torch.eye(m, dtype=torch.bool, device=device)
    relation = (error * off_diag).sum() / max(2 * m * (m - 1), 1)
    return dict(loss_kd_query_cls=cls, loss_kd_query_box=box, loss_kd_region=relation)
