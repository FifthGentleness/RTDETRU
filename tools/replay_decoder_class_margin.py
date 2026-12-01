"""Measure decoder class-margin supervision on a frozen 640px VisDrone diagnostics cache.

Run from the repository root, for example:
    python tools/replay_decoder_class_margin.py runs/diagnostics/rtdetr_core_20261130/combined.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics.utils.loss_plugins import build_loss
from ultralytics.utils.metrics import bbox_iou


def class_margin(logits, classes):
    target = logits.gather(1, classes[:, None]).squeeze(1)
    other = logits.scatter(1, classes[:, None], -torch.inf).amax(dim=1)
    return target - other


@torch.no_grad()
def replay(cache):
    with np.load(cache, allow_pickle=False) as data:
        boxes = torch.stack([torch.from_numpy(data[f"L{i}_query_box_xywh"]).float() for i in (2, 3)])
        probabilities = torch.stack([torch.from_numpy(data[f"L{i}_query_class_probability"]).float() for i in (2, 3)])
        logits = probabilities.logit(eps=torch.finfo(torch.float32).eps)
        labels, offsets = torch.from_numpy(data["labels"]), data["label_offsets"]

    criterion = build_loss("decoder_class_margin", nc=logits.shape[-1])
    pairs, image_losses = [], []
    for i in range(boxes.shape[1]):
        gt = labels[offsets[i]:offsets[i + 1]]
        classes, targets = gt[:, 0].long(), gt[:, 1:]
        layer_boxes, layer_scores = boxes[:, i:i + 1], logits[:, i:i + 1]
        batch = {"bboxes": targets, "cls": classes, "gt_groups": [len(gt)]}
        matches = criterion.matcher(layer_boxes[-1], layer_scores[-1], targets, classes, batch["gt_groups"])
        query, target = matches[0]
        actual = criterion._margin_loss(layer_boxes, layer_scores, batch, matches)
        image_losses.append(float(actual))

        q2, q3 = [bbox_iou(b[0, query], targets[target], xywh=True).flatten() for b in layer_boxes]
        m2, m3 = [class_margin(z[0, query], classes[target]) for z in layer_scores]
        gap = (m2.clamp(max=2.0) - m3).clamp_min(0.0)
        eligible = (q2 >= 0.5) & (m2 > 0.0)
        penalty = F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none", beta=1.0)
        weighted = 0.25 * eligible * q3 * penalty
        expected = weighted.sum() / max(len(target), 1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7, msg=f"Formula differs on image {i}")

        wh = targets[target, 2:] * 640.0
        pairs.append(torch.stack((q3, wh.prod(1).sqrt(), wh.amin(1), eligible, weighted), dim=1))

    q3, size, short, eligible, weighted = torch.cat(pairs).T
    active = weighted > 0
    small = size < 32
    groups = {
        "all": torch.ones_like(active), "iou_lt_0.50": q3 < 0.5,
        "iou_0.50_to_0.75": (q3 >= 0.5) & (q3 < 0.75), "iou_ge_0.75": q3 >= 0.75,
        "small": small, "small_short_lt_8": small & (short < 8),
        "small_short_8_to_16": small & (short >= 8) & (short < 16),
        "small_short_ge_16": small & (short >= 16), "medium": (size >= 32) & (size < 96),
        "large": size >= 96,
    }
    stats = {}
    for group, selected in groups.items():
        count = int(selected.sum())
        contribution = weighted[selected].double().sum().item()
        stats[group] = {
            "matches": count, "teacher_eligible": int(eligible[selected].sum()), "active": int(active[selected].sum()),
            "weighted_loss_sum": contribution, "loss_per_match_in_group": contribution / max(count, 1),
        }
    return {
        "cache": str(cache), "images": len(image_losses), "gt": len(labels),
        "mean_loss_per_image": float(np.mean(image_losses)), "groups": stats,
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("cache", type=Path, help="NPZ from the 640px per-query decoder diagnostics")
    torch.set_num_threads(2)
    print(json.dumps(replay(args.parse_args().cache), indent=2))
