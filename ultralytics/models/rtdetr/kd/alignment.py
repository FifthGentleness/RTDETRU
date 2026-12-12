"""Image-local GT identity is the only cross-model query correspondence used in A and B."""

import torch


def align(boxes, logits, match, count, offset=0):
    """Gather differentiable student rows and pad unmatched GTs. Matcher GT indices are batch-global."""
    q, g = (x.to(device=boxes.device, dtype=torch.long) for x in match)
    g = g - offset
    if (g < 0).any() or (g >= count).any():
        raise ValueError("Matcher returned an index belonging to another image")
    ids = torch.full((count,), -1, device=boxes.device, dtype=torch.long)
    ids[g] = q
    return {"query_id": ids,
            "boxes": boxes.new_zeros((count, 4)).index_copy(0, g, boxes[q]),
            "logits": logits.new_zeros((count, logits.shape[-1])).index_copy(0, g, logits[q])}


@torch.no_grad()
def align_teacher(boxes, logits, gt, labels):
    """Same focal/L1/GIoU costs as the local HungarianMatcher, without importing YOLO in the Dome env."""
    from scipy.optimize import linear_sum_assignment

    if not len(gt) or not len(boxes):
        idx = labels.new_empty(0)
        return align(boxes, logits, (idx, idx), len(gt))
    p = logits.float().sigmoid()[:, labels]
    cls = -.25 * (1 - p).square() * (p + 1e-8).log() + .75 * p.square() * (1 - p + 1e-8).log()
    a, b = boxes.float()[:, None], gt.float()[None]
    a0, a1 = a[..., :2] - a[..., 2:] / 2, a[..., :2] + a[..., 2:] / 2
    b0, b1 = b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2
    intersection = (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp_min(0).prod(-1)
    union = a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - intersection + 1e-7
    outer = (torch.maximum(a1, b1) - torch.minimum(a0, b0)).prod(-1) + 1e-7
    giou = intersection / union - (outer - union) / outer
    cost = 2 * cls + 5 * (a - b).abs().sum(-1) + 2 * (1 - giou)
    q, g = linear_sum_assignment(cost.cpu().numpy())
    return align(boxes, logits, (torch.from_numpy(q), torch.from_numpy(g)), len(gt))
