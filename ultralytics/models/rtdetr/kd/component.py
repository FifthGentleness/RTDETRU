"""Select teacher components by trial replacement on each matched student query."""

import math

import torch
import torch.nn.functional as F

from ultralytics.utils.metrics import bbox_iou


@torch.no_grad()
def _class_choice(student, target, labels, q3, d2_logits, q2, alpha):
    """The fused margin is separable. Attribute each improvement to the class causing it."""
    baseline = student.sigmoid()
    if alpha:
        if (d2_logits is None or d2_logits.ndim != 2 or d2_logits.shape[1] != student.shape[1]
                or q2 is None or q2.shape != q3.shape):
            raise ValueError("Fusion requires all D2 logits [Q,C] and GT-aligned D2 query IDs [N]")
        # Reserve index zero for unmatched IDs. A free D2 slot is usable, but a slot
        # assigned to another GT would mix evidence from two distinct instances.
        occupied = q3.new_zeros(len(d2_logits) + 1, dtype=torch.bool)
        occupied.scatter_(0, q2.long() + 1, True)
        conflict = occupied[q3 + 1] & (q2 != q3)
        aux = d2_logits[q3.clamp_min(0)].float().sigmoid()
        baseline = alpha * aux + (1 - alpha) * baseline
        target = alpha * aux + (1 - alpha) * target

    classes = torch.arange(student.shape[1], device=student.device)
    true = labels[:, None] == classes
    rival = baseline.masked_fill(true, -1).argmax(1)
    wrong = (rival[:, None] == classes) & ~true
    # Trying both replacements adds their individual gains. A tiny change to the
    # rival must not halve the true-class gradient (or inherit its weight).
    old_max = baseline.masked_fill(true, 0).amax(1)
    new_max = torch.where(wrong, target, baseline).masked_fill(true, 0).amax(1)
    weight = true * (target - baseline).clamp_min(0) + wrong * (old_max - new_max).clamp_min(0)[:, None]
    if alpha:
        weight = weight.masked_fill(conflict[:, None], 0)
    return weight


def _iou(a, b):
    """Broadcast IoU of normalized cxcywh boxes."""
    ca, ra = a[..., :2], a[..., 2:] * .5
    cb, rb = b[..., :2], b[..., 2:] * .5
    overlap = torch.minimum(ca + ra, cb + rb) - torch.maximum(ca - ra, cb - rb)
    inter = overlap.clamp_min(0).prod(-1)
    return inter / (a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter).clamp_min(1e-12)


@torch.no_grad()
def _box_choice(student, target, gt, shift):
    """Compare no change, center only, size only and full replacement against the same references."""
    center = torch.cat((target[:, :2], student[:, 2:]), 1)
    size = torch.cat((student[:, :2], target[:, 2:]), 1)
    trials = torch.stack((student, center, size, target), dim=1)
    refs = gt[:, None]
    if shift:
        offsets = gt.new_tensor([[0, 0, 0, 0], [shift, 0, 0, 0], [-shift, 0, 0, 0],
                                 [0, shift, 0, 0], [0, -shift, 0, 0]])
        refs = refs + offsets
    quality = _iou(trials[:, :, None], refs[:, None])
    gain = quality - quality[:, :1]
    # Perturbations affect reliability only. The original GT must also improve.
    score = gain[:, :, 0].clamp_min(0) * (gain > 0).float().mean(2)
    weight, choice = score.max(1)
    mask = torch.stack(((choice == 1) | (choice == 3), choice >= 2), 1)
    return mask.repeat_interleave(2, dim=1), weight


def component_loss(gt_boxes, labels, student, teacher, *, d2_logits=None, d2_query_id=None, imgsz=640,
                   fusion_alpha=.6, shift_px=.5, native_box_grad=None, stats=None, reduction="mean", **_):
    """Independent classification and box KD on aligned non-DN queries for one image.

    The two selectors use detached FP32 predictions. Only selected student D3
    components receive gradients. Set fusion_alpha or shift_px to zero to ablate
    D2 fusion or the five-position stability test respectively. Use reduction="sum"
    when the caller divides both terms by the matched pair count across the batch.
    """
    if not (0 <= fusion_alpha <= 1 and math.isfinite(shift_px) and shift_px >= 0
            and math.isfinite(imgsz) and imgsz > 0):
        raise ValueError("Require fusion_alpha in [0,1], finite shift_px >= 0 and imgsz > 0")
    labels = labels.reshape(-1).long()
    n = len(labels)
    q3, qt = student["query_id"].long(), teacher["query_id"]
    s_logits, s_boxes = student["logits"].float(), student["boxes"].float()
    t_prob = teacher["logits"].detach().float().sigmoid()
    t_boxes = teacher["boxes"].detach().float()
    if (s_logits.ndim != 2 or s_logits.shape[0] != n or s_logits.shape[1] < 1 or t_prob.shape != s_logits.shape
            or q3.shape != (n,) or qt.shape != (n,) or gt_boxes.shape != (n, 4)
            or s_boxes.shape != (n, 4) or t_boxes.shape != (n, 4)):
        raise ValueError("Teacher and student predictions must be aligned to the same GT rows and class order")
    if reduction not in ("mean", "sum"):
        raise ValueError("Expected mean or sum reduction")
    with torch.no_grad():
        matched = (q3 >= 0) & (qt >= 0)
        gt = gt_boxes.float()
        # The native VarifocalLoss trains the true score toward the *student*
        # box IoU. Use that exact bound in both the trial and its soft label.
        quality = bbox_iou(s_boxes.detach(), gt, xywh=True).clamp(0, 1)
        y = labels[:, None]
        t_prob.scatter_(1, y, torch.minimum(t_prob.gather(1, y), quality))
        cls_gain = _class_choice(s_logits, t_prob, labels, q3, d2_logits, d2_query_id, fusion_alpha)
        cls_gain *= matched[:, None]

        # Reject individually worse coordinates, even if another coordinate
        # could compensate for them. Do not train past the GT on overshoot.
        source = s_boxes.detach()
        closer = (t_boxes - gt).abs() < (source - gt).abs()
        if native_box_grad is not None:
            if native_box_grad.shape != source.shape:
                raise ValueError("Expected GT-aligned native D3 box gradients [N,4]")
            # A GIoU step can oppose a per-coordinate L1 step. In that case
            # leave this coordinate to the native detection objective.
            closer &= (source - t_boxes) * native_box_grad >= 0
        projected = t_boxes.clamp(min=source.minimum(gt), max=source.maximum(gt))
        safe_box = torch.where(closer, projected, source)
        box_mask, box_gain = _box_choice(source, safe_box, gt, shift_px / imgsz)
        box_gain *= matched
        # Relative error per axis, with one f3 cell as a floor. A forced
        # match several object widths away must not dominate the batch.
        scale = gt[:, 2:].clamp_min(8. / imgsz).repeat(1, 2)
        scale = torch.maximum(scale, (source - gt).abs())
        pairs = matched.sum()
        if stats is not None:
            stats.update(loss_kd_cls=(cls_gain > 0).any(1).sum(), loss_kd_box=(box_gain > 0).sum(),
                         paired=pairs)

    cls = F.binary_cross_entropy_with_logits(s_logits, t_prob, reduction="none")
    box = ((s_boxes - safe_box).abs() / scale * box_mask).sum(1)
    denom = pairs.clamp_min(1) if reduction == "mean" else 1
    return {"loss_kd_cls": (cls * cls_gain).sum() / denom, "loss_kd_box": (box * box_gain).sum() / denom}
