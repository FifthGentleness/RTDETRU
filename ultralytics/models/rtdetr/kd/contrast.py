"""Compensate for directional object/background contrast lost during P2 -> f3 fusion."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def _regions(boxes, ignored, width):
    """Normalized rectangles. Keep the same physical strips at all three resolutions."""
    center, half = boxes[:, :2], boxes[:, 2:] / 2
    x0, y0 = (center - half).unbind(-1)
    x1, y1 = (center + half).unbind(-1)
    top = torch.stack((x0, y0 - width, x1, y0), 1)
    bottom = torch.stack((x0, y1, x1, y1 + width), 1)
    left = torch.stack((x0 - width, y0, x0, y1), 1)
    right = torch.stack((x1, y0, x1 + width, y1), 1)
    fg = torch.cat((boxes, ignored), 0)
    fg = torch.cat((fg[:, :2] - fg[:, 2:]/2, fg[:, :2] + fg[:, 2:]/2), 1)
    return torch.cat((fg, top, bottom, left, right), 0).clamp_(0, 1)


@torch.no_grad()
def _support(rectangles, n_fg, height, width):
    """Enumerate only intersected grid cells, with exact fractional overlap weights."""
    edges = rectangles * rectangles.new_tensor([width, height, width, height])
    # Prevent roundoff at integer boundaries from creating a spurious occupied row.
    edges = torch.where((edges - edges.round()).abs() < 1e-5, edges.round(), edges)
    lo, hi = edges[:, :2], edges[:, 2:]
    start = lo.floor().long()
    extent = (hi.ceil().long() - start).clamp_min(0)
    counts = extent.prod(1)
    offsets = counts.cumsum(0) - counts
    region = torch.repeat_interleave(counts)
    index = torch.arange(len(region), device=region.device) - offsets[region]
    cols = extent[region, 0]
    xy = start[region] + torch.stack((index % cols, index // cols), 1)
    cell = xy[:, 1]*width + xy[:, 0]
    overlap = (torch.minimum(hi[region], xy + 1) - torch.maximum(lo[region], xy)).clamp_min(0).prod(1)

    # A foreground cell must have a unique owner; a background cell may have none.
    # Ignored rectangles count as owners too, but never generate a training target.
    fg = (region < n_fg).long()
    hits = cell.new_zeros(height*width).scatter_add_(0, cell, fg)
    weights = overlap * (hits[cell] == fg)
    area = weights.new_zeros(len(rectangles)).scatter_add_(0, region, weights)
    return cell, offsets, weights / area[region].clamp_min(1e-8), hits == 0


@torch.no_grad()
def _reference(pixels, clean, height, width, spacing):
    """Median cosine distances from clean background pairs at nearby separations.

    Use a deterministic lattice and dyadic distance bins, so memory doesn't grow
    with the number of objects. Horizontal and vertical statistics are separate.
    """
    good = clean & (pixels.norm(dim=1) > 1e-6)
    values = []
    for axis, length in enumerate((width, height)):
        if length < 2:
            values.append(spacing.new_zeros(len(spacing)))
            continue
        distances = torch.arange((length//2).bit_length(), device=pixels.device)
        gaps = 2 ** distances
        nx = min(12, width//2 if axis == 0 else width)
        ny = min(12, height//2 if axis == 1 else height)
        xs = (torch.arange(nx, device=pixels.device) + .5) / nx
        ys = (torch.arange(ny, device=pixels.device) + .5) / ny
        x = ((width - gaps[:, None]*(axis == 0))*xs).long()
        y = ((height - gaps[:, None]*(axis == 1))*ys).long()
        a = (y[:, :, None]*width + x[:, None, :]).flatten(1)
        b = a + gaps[:, None]*(1 if axis == 0 else width)
        valid = good[a] & good[b]
        distance = (1 - F.cosine_similarity(pixels[a], pixels[b], dim=-1)).clamp_min_(0)
        median = distance.masked_fill(~valid, torch.nan).nanmedian(dim=1).values
        median = torch.where((valid.sum(1) >= 3) & (median > 1e-6), median, 0.)
        nearest = (spacing[:, axis, None] - gaps).abs().argmin(1)
        values.append(median[nearest])
    x, y = values
    return torch.stack((y, y, x, x), 1)


def _contrast(feature, boxes, imgsz, ignore_boxes):
    if feature.ndim != 3 or boxes.ndim != 2 or boxes.shape[1] != 4 or imgsz <= 0:
        raise ValueError("Expected a [C,H,W] feature, [N,4] boxes and positive student image size")
    boxes = boxes.detach().to(device=feature.device, dtype=torch.float32)
    ignored = boxes[:0] if ignore_boxes is None else ignore_boxes.detach().to(boxes)
    if ignored.ndim != 2 or ignored.shape[1] != 4:
        raise ValueError("Expected normalized [M,4] ignore boxes in cxcywh format")
    n = len(boxes)
    if not n:
        return feature.float().reshape(-1)[:0].view(0, 4), boxes.bool()
    _, h, w = feature.shape
    band = 8. / imgsz  # One student f3 cell; teacher may have a different resolution.
    rects = _regions(boxes, ignored, band)
    owners = n + len(ignored)
    cell, offsets, weights, clean = _support(rects, owners, h, w)
    pixels = feature.float().flatten(1).T.contiguous()
    # Sparse weighted means without materializing [N,C,H,W] or [all_hits,C].
    pools = F.embedding_bag(cell, pixels, offsets, mode="sum", per_sample_weights=weights)
    obj = pools[:n, None, :]
    bg = pools[owners:].reshape(4, n, -1).transpose(0, 1)
    spacing = (boxes[:, 2:] + band)*boxes.new_tensor([w, h])/2
    ref = _reference(pixels, clean, h, w, spacing)
    valid = (ref > 0) & (obj.norm(dim=2) > 1e-6) & (bg.norm(dim=2) > 1e-6)
    r = (1 - F.cosine_similarity(obj, bg, dim=2)).clamp_min(0)
    return (r / (r + ref + 1e-6)).masked_fill(~valid, 0.), valid


@torch.no_grad()
def contrast_targets(f3, boxes, *, imgsz=640, ignore_boxes=None, **_):
    """Cache four scalars and four validity bits per GT, in top/bottom/left/right order."""
    d, valid = _contrast(f3, boxes, imgsz, ignore_boxes)
    return {"contrast_d": d, "contrast_valid": valid}


def contrast_loss(features, boxes, cache, *, imgsz=640, ignore_boxes=None, stats=None, **_):
    """One-sided compensation bounded by both the teacher and the pre-fusion contrast."""
    target = cache["contrast_d"].detach().float()
    available = cache["contrast_valid"].bool()
    if target.shape != (len(boxes), 4) or available.shape != target.shape:
        raise ValueError("Directional contrast cache must contain four entries per GT")
    with torch.no_grad():
        p2, valid_p2 = _contrast(features["p2"], boxes, imgsz, ignore_boxes)
        ceiling = torch.minimum(p2, target)
    f3, valid_f3 = _contrast(features["f3"], boxes, imgsz, ignore_boxes)
    valid = available & valid_p2 & valid_f3
    residual = (ceiling - f3).clamp_min(0).masked_fill(~valid, 0.)
    if stats is not None:
        stats["loss_kd_contrast"] = (residual > 0).sum()
        stats["valid_directions"] = valid.sum()
    per_object = residual.square().sum(1) / valid.sum(1).clamp_min(1)
    return per_object.sum() / valid.any(1).sum().clamp_min(1)
