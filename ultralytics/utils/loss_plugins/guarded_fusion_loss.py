# Ultralytics YOLO, AGPL-3.0 license
"""Training-only transfer of adjacent-layer class probabilities to the final RT-DETR scores."""

import math

import torch

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou


class RTDETRDetectionLossGuardedFusion(RTDETRDetectionLoss):
    """Add one probability regression term on regular queries with consistent GT ownership."""

    def __init__(self, *args, d2_weight=0.60, gain=1.0, background_iou=0.50, **kwargs):
        kwargs.setdefault('use_vfl', True)
        super().__init__(*args, **kwargs)
        if not 0 <= d2_weight <= 1 or not 0 < background_iou <= 1:
            raise ValueError('Require 0 <= d2_weight <= 1 and 0 < background_iou <= 1')
        if not math.isfinite(gain) or gain < 0:
            raise ValueError('gain must be finite and non-negative')
        if gain and d2_weight and (not self.aux_loss or self.use_uni_match):
            raise ValueError('Guarded fusion requires independent auxiliary Hungarian assignments')
        self.d2_weight = d2_weight
        self.gain = gain
        self.background_iou = background_iou

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        boxes, scores = preds
        # The regular stack starts with the encoder. Validation returns only encoder + D3.
        if not (self.training and torch.is_grad_enabled() and self.gain and self.d2_weight
                and len(scores) >= 3 and batch['bboxes'].numel()):
            return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        # Native loss matches D3 first, then encoder through D2. DN has prescribed assignments.
        # Reuse both matches without a second Hungarian pass or storing tensors on the module.
        assignments = []

        def remember(_matcher, _inputs, matches):
            assignments.append(matches)

        with self.matcher.register_forward_hook(remember):
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
        if len(assignments) != len(scores):
            raise RuntimeError('Expected one independent match per regular prediction layer')

        p3 = scores[-1].float().sigmoid()
        target, weight = self._targets(boxes[-1], scores[-2], p3, batch, assignments[-1], assignments[0])
        count = sum(len(src) for src, _ in assignments[0])
        losses['loss_guarded_fusion'] = self.gain * (weight * (p3 - target).square()).sum() / max(count, 1)
        return losses

    @torch.no_grad()
    def _targets(self, boxes, d2_logits, p3, batch, d2_matches, d3_matches):
        """Project the detached mixture onto the segment from each D3 score to its native VFL target."""
        p3 = p3.detach()
        mixed = torch.lerp(p3, d2_logits.float().sigmoid(), self.d2_weight)
        boxes, gt = boxes.float(), batch['bboxes'].float()

        # Match indices refer to the concatenated GT list. Two -1 entries denote stable background.
        owners = []
        for matches in (d2_matches, d3_matches):
            idx, ids = self._get_index(matches)
            owner = torch.full(p3.shape[:2], -1, dtype=torch.long, device=p3.device)
            owner[idx] = ids.to(p3.device)
            owners.append(owner)
        eligible = owners[0] == owners[1]

        # A high-overlap, unmatched prediction in a crowd may still represent a real object.
        for i, image_gt in enumerate(gt.split(batch['gt_groups'])):
            if len(image_gt):
                overlaps = bbox_iou(boxes[i, :, None], image_gt[None], xywh=True).squeeze(-1)
                eligible[i] &= (owners[1][i] >= 0) | (overlaps.amax(-1) < self.background_iou)

        idx, ids = self._get_index(d3_matches)
        labels = batch['cls'][ids]
        eligible[idx] &= mixed[idx].argmax(-1) == labels
        quality = bbox_iou(boxes[idx], gt[ids], xywh=True).squeeze(-1).clamp(0, 1)
        true_class = (*idx, labels)
        native = torch.zeros_like(p3)
        native[true_class] = quality
        target = mixed.clamp(min=p3.minimum(native), max=p3.maximum(native))

        # The detached p3 factor keeps easy negative gradients cubic in p3, as in VFL.
        # True-class corrections are quality weighted and cannot overshoot the original IoU target.
        weight = p3.clone()
        weight[true_class] = quality
        return target, weight * eligible.unsqueeze(-1)
