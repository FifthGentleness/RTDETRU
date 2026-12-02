# Ultralytics YOLO, AGPL-3.0 license
"""Retain reliable penultimate-layer class evidence in the final RT-DETR decoder layer."""

import math

import torch
import torch.nn.functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou


class RTDETRDetectionLossDecoderClassMargin(RTDETRDetectionLoss):
    """Teach a matched query a one-sided foreground margin while VFL supervises its absolute score."""

    def __init__(self, *args, margin_gain=0.25, **kwargs):
        kwargs.setdefault('use_vfl', True)
        super().__init__(*args, **kwargs)
        if not math.isfinite(margin_gain) or margin_gain < 0:
            raise ValueError('margin_gain must be finite and non-negative')
        self.margin_gain = margin_gain

    @staticmethod
    def _class_margin(logits, labels):
        target = logits.gather(1, labels[:, None]).squeeze(1)
        rivals = logits.scatter(1, labels[:, None], -torch.inf)
        return target - rivals.max(dim=1).values

    def _margin_loss(self, boxes, scores, batch, matches):
        idx, gt_idx = self._get_index(matches)
        if gt_idx.numel() == 0:
            return scores.new_zeros((), dtype=torch.float32)
        labels = batch['cls'][gt_idx]
        with torch.no_grad():
            gt = batch['bboxes'][gt_idx].float()
            teacher_iou = bbox_iou(boxes[-2][idx].float(), gt, xywh=True).squeeze(-1)
            final_iou = bbox_iou(boxes[-1][idx].float(), gt, xywh=True).squeeze(-1)
            teacher = self._class_margin(scores[-2][idx].float(), labels)
            weight = final_iou * (teacher_iou >= 0.5) * (teacher > 0)

        student = self._class_margin(scores[-1][idx].float(), labels)
        deficit = (teacher.clamp(max=2.0) - student).relu()
        penalty = F.smooth_l1_loss(deficit, torch.zeros_like(deficit), reduction='none', beta=1.0)
        return self.margin_gain * (weight * penalty).mean()

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        boxes, scores = preds
        # The stack starts with the encoder. Native evaluation returns only one decoder layer.
        if not self.margin_gain or scores.shape[0] < 3 or self.nc < 2:
            return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        final_boxes_ptr = boxes[-1].data_ptr()
        final_matches = []

        def record_final_match(_matcher, inputs, assignment):
            # Native loss indexes the stack again, producing a view of the same D3 storage.
            if inputs[0].data_ptr() == final_boxes_ptr and inputs[2] is batch['bboxes']:
                final_matches.append(assignment)

        with self.matcher.register_forward_hook(record_final_match):
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
        matches, = final_matches
        losses['loss_class_margin'] = self._margin_loss(boxes, scores, batch, matches)
        return losses
