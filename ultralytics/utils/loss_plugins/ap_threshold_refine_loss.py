# Ultralytics YOLO, AGPL-3.0 license
"""Train the final RT-DETR output for stricter overlap and fewer class confusions."""

import math

import torch
import torch.nn.functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy


class RTDETRDetectionLossAPThresholdRefine(RTDETRDetectionLoss):
    """Add GT-based boundary refinement and a quality-dependent rival-class margin."""

    innovation_schedule = True

    def __init__(
        self,
        *args,
        start_fraction=0.30,
        full_fraction=0.55,
        threshold_gain=0.55,
        edge_gain=0.65,
        rival_gain=0.40,
        side_floor_px=8.0,
        small_side_px=32.0,
        small_boost=0.75,
        **kwargs,
    ):
        kwargs.setdefault('use_vfl', True)
        super().__init__(*args, **kwargs)
        if not 0 <= start_fraction < full_fraction <= 1:
            raise ValueError('Require 0 <= start_fraction < full_fraction <= 1')
        if not all(math.isfinite(x) and x >= 0 for x in (threshold_gain, edge_gain, rival_gain, small_boost)):
            raise ValueError('Loss gains and small_boost must be finite and non-negative')
        if not 0 < side_floor_px < small_side_px < math.inf:
            raise ValueError('Require 0 < side_floor_px < small_side_px < infinity')
        self.start_fraction = start_fraction
        self.full_fraction = full_fraction
        self.threshold_gain = threshold_gain
        self.edge_gain = edge_gain
        self.rival_gain = rival_gain
        self.side_floor_px = side_floor_px
        self.small_side_px = small_side_px
        self.small_boost = small_boost
        self._strength = 0.0

    def set_epoch(self, epoch, total_epochs):
        """Ramp by training epoch so a resumed run uses the same schedule."""
        progress = (epoch + 1) / max(total_epochs, 1)
        t = (progress - self.start_fraction) / (self.full_fraction - self.start_fraction)
        t = min(1.0, max(0.0, t))
        self._strength = t * t * (3.0 - 2.0 * t)

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        active = self.training and torch.is_grad_enabled() and self._strength and (
            self.threshold_gain or self.edge_gain or (self.rival_gain and self.nc > 1)
        )
        if not active or not batch['bboxes'].numel():
            return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        # Native loss matches the final regular layer before its auxiliary and DN layers.
        final_assignment = []

        def capture_first_match(_matcher, _inputs, matches):
            if not final_assignment:
                final_assignment.extend(matches)

        with self.matcher.register_forward_hook(capture_first_match):
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        idx, gt_idx = self._get_index(final_assignment)
        if gt_idx.numel():
            losses.update(self._refine(preds[0][-1][idx], preds[1][-1][idx], batch, gt_idx))
        return losses

    def _refine(self, boxes, logits, batch, gt_idx):
        # Pixel coordinates keep IoU epsilon and edge normalizers meaningful for tiny boxes.
        with torch.autocast(device_type=boxes.device.type, enabled=False):
            height, width = batch.get('image_hw', (640, 640))
            scale = boxes.new_tensor((width, height, width, height), dtype=torch.float32)
            boxes = boxes.float() * scale
            gt = batch['bboxes'][gt_idx].detach().float() * scale
            iou = bbox_iou(boxes, gt, xywh=True).squeeze(-1).clamp(0.0, 1.0)
            thresholds = torch.linspace(0.50, 0.95, 10, device=iou.device, dtype=iou.dtype)
            survival = ((iou[:, None] - thresholds) / 0.04).sigmoid().mean(dim=1)

            short_side = gt[:, 2:].amin(dim=1)
            small = ((self.small_side_px - short_side) / (self.small_side_px - self.side_floor_px)).clamp(0.0, 1.0)
            size_weight = 1.0 + self.small_boost * small
            # GIoU still handles disjoint matches. The new box terms focus on refinement.
            quality = iou.detach()
            box_weight = size_weight * ((quality - 0.35) / 0.20).clamp(0.0, 1.0)
            losses = {}
            if self.threshold_gain:
                box_risk = (1.0 - survival) * box_weight
                losses['loss_ap_threshold'] = self._strength * self.threshold_gain * box_risk.mean()
            if self.edge_gain:
                side_scale = gt[:, 2:].clamp_min(self.side_floor_px).repeat(1, 2)
                residual = (xywh2xyxy(boxes) - xywh2xyxy(gt)) / side_scale
                edge_cost = F.smooth_l1_loss(
                    residual, torch.zeros_like(residual), beta=0.05, reduction='none'
                )
                edge_cost = 0.5 * (edge_cost.mean(dim=1) + edge_cost.amax(dim=1))
                losses['loss_ap_edge'] = self._strength * self.edge_gain * (edge_cost * box_weight).mean()
            if self.rival_gain and self.nc > 1:
                labels = batch['cls'][gt_idx].reshape(-1, 1)
                logits = logits.float()
                # Only the most competitive wrong class receives this extra score gradient.
                correct = logits.detach().gather(1, labels).squeeze(1)
                rival = logits.scatter(1, labels, -torch.inf).amax(dim=1)
                margin = 0.25 + 0.90 * survival.detach()
                deficit = (rival - correct + margin).clamp_min(0.0)
                penalty = F.smooth_l1_loss(deficit, torch.zeros_like(deficit), beta=0.5, reduction='none')
                # The previous class-margin probe lost large-object AP. Restrict this term to short sides.
                weight = small * size_weight * ((quality - 0.50) / 0.25).clamp(0.0, 1.0)
                losses['loss_ap_rival'] = self._strength * self.rival_gain * (weight * penalty).mean()
        return losses
