"""Area-balanced shallow feature supervision for one aligned image view."""

import torch
import torch.nn.functional as F


def _energy(p2):
    if p2.ndim != 3 or not all(p2.shape):
        raise ValueError("Expected a nonempty [C,H,W] P2 feature map")
    return (p2.float().square().mean(0) + 1e-8).sqrt()


@torch.no_grad()
def area_target(p2, *, imgsz):
    """Cache one RMS map. Normalization is deferred until the ignore mask is available."""
    if not isinstance(imgsz, int) or imgsz <= 0 or imgsz % 4:
        raise ValueError("Expected a positive student input size divisible by four")
    energy = _energy(p2)
    size = imgsz // 4
    if energy.shape == (size, size):
        return energy
    if min(energy.shape) >= size:
        return F.interpolate(energy[None, None], size=(size, size), mode="area")[0, 0]
    return F.interpolate(energy[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]


def _coverage(boxes, h, w):
    """Separable fractional overlaps of normalized cxcywh boxes with unit P2 cells."""
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Expected normalized [N,4] boxes")
    center, size = boxes.float().split(2, dim=1)
    lo, hi = center - size / 2, center + size / 2

    def axis(dim, length):
        grid = torch.arange(length, dtype=torch.float32, device=boxes.device)
        # Adjacent boxes may share an edge represented a few ulps apart.
        def edge(coords):
            v = coords[:, dim:dim + 1] * length
            return torch.where((v - v.round()).abs() <= 2 * torch.finfo(v.dtype).eps * length, v.round(), v)
        start = torch.maximum(edge(lo), grid)
        end = torch.minimum(edge(hi), grid + 1)
        return (end - start).clamp_min(0)

    return axis(0, w), axis(1, h)


@torch.no_grad()
def _area_weights(boxes, h, w, ignore_boxes, context_weight):
    # Only [N,W], [N,H] and [H,W] intermediates, including for densely annotated images.
    valid = torch.ones((h, w), device=boxes.device)
    if ignore_boxes is not None and len(ignore_boxes):
        ix, iy = _coverage(ignore_boxes, h, w)
        valid.masked_fill_(iy.T @ ix > 0, 0)
    x, y = _coverage(boxes, h, w)
    # Divide by the visible projected area before excluding ignored cells. Each
    # unobstructed object contributes unit mass, including sub-cell objects.
    x = x / x.sum(1, keepdim=True).clamp_min(1e-12)
    y = y / y.sum(1, keepdim=True).clamp_min(1e-12)
    weight = (y.T @ x) * valid
    count = (((y @ valid) * x).sum(1) > 0).sum()
    if context_weight:
        outer = F.max_pool2d(weight[None], 3, stride=1, padding=1)[0]
        ring = outer.masked_fill(weight > 0, 0) * valid
        # Cap total context mass as well as per-cell weight. A single-cell
        # object would otherwise receive 8 * context_weight in its halo.
        cap = (weight.sum() / ring.sum().clamp_min(1e-8)).clamp(max=1.)
        weight = weight + context_weight * cap * ring
    return weight, valid, count


def _standardize(energy, valid):
    # Unselected locations can establish a scale, but should not receive
    # gradients through the spatial mean and variance.
    with torch.no_grad():
        count = valid.sum().clamp_min(1)
        mean = (energy * valid).sum() / count
        inv_std = torch.rsqrt(((energy - mean) * valid).square().sum() / count + 1e-6)
    return (energy - mean) * valid * inv_std


def area_loss(p2, boxes, target, *, ignore_boxes=None, context_weight=0.1, stats=None, **params):
    """Compare spatially standardized student and teacher P2 energies on valid objects."""
    if not 0 <= context_weight <= 1:
        raise ValueError("context_weight must be in [0, 1]")
    student = _energy(p2)
    if target.shape != student.shape:
        raise ValueError("Cached teacher energy must match the student's P2 grid")
    with torch.autocast(device_type=student.device.type, enabled=False):
        weight, valid, count = _area_weights(boxes, *student.shape, ignore_boxes, context_weight)
        residual = _standardize(student, valid) - _standardize(target.detach().float(), valid)
        if stats is not None:
            stats["loss_kd_area"] = count
        return (weight * residual.square()).sum() / weight.sum().clamp_min(1e-8)
