"""IoU-guided pairwise classification ranking for final regular RT-DETR queries."""

import math

import torch
import torch.nn.functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou


class RTDETRDetectionLossD3Rank(RTDETRDetectionLoss):
    """Rank each well-localized Hungarian match above its strongest eligible duplicate."""

    def __init__(self, *args, rank_gain=0.1, positive_iou=0.5, competitor_iou=0.3,
                 min_iou_gap=0.1, **kwargs):
        kwargs.setdefault("use_vfl", True)
        super().__init__(*args, **kwargs)
        if not math.isfinite(rank_gain) or rank_gain < 0:
            raise ValueError("rank_gain must be finite and nonnegative")
        if not 0 < competitor_iou <= positive_iou <= 1 or not 0 < min_iou_gap <= 1 - competitor_iou:
            raise ValueError("D3Rank needs 0 < competitor_iou <= positive_iou <= 1 and a feasible positive IoU gap")
        self.rank_gain = rank_gain
        self.positive_iou = positive_iou
        self.competitor_iou = competitor_iou
        self.min_iou_gap = min_iou_gap
        self._rank_terms = None

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        if not (self.training and torch.is_grad_enabled() and self.rank_gain):
            return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        # Add the term after the native loss has built the auxiliary and denoising keys.
        terms = {}
        self._rank_terms = terms
        try:
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)
        finally:
            self._rank_terms = None
        losses.update(terms)
        return losses

    def _get_loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                  masks=None, gt_mask=None, postfix="", match_indices=None):
        # The first regular call is D3. Reuse this assignment for native VFL and box supervision.
        if self._rank_terms is not None and not postfix:
            terms = self._rank_terms
            self._rank_terms = None
            if match_indices is None:
                match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                                             masks=masks, gt_mask=gt_mask)
            terms["loss_d3_rank"] = self.rank_gain * self._ranking_loss(
                pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, match_indices
            )
        return super()._get_loss(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                                 masks, gt_mask, postfix, match_indices)

    @torch.no_grad()
    def _mine(self, boxes, scores, gt_boxes, positive, target, labels):
        """Pick one unmatched, same-class rival per target with a clear IoU disadvantage."""
        iou = bbox_iou(boxes.float()[:, None], gt_boxes.float()[None], xywh=True).squeeze(-1)
        top_iou, top_gt = iou.topk(min(2, len(gt_boxes)), dim=1)
        quality, owner = top_iou[:, 0], top_gt[:, 0]
        # Avoid ambiguous ownership in crowds, even if the neighboring object has the same class.
        runner_up = top_iou[:, 1] if len(gt_boxes) > 1 else 0.0
        unambiguous = quality - runner_up >= self.min_iou_gap
        reliable = unambiguous[positive] & (owner[positive] == target) & (quality[positive] >= self.positive_iou)
        rival = unambiguous & (quality >= self.competitor_iou)
        rival[positive] = False
        eligible = rival[:, None] & reliable[None] & (owner[:, None] == target[None])
        eligible &= scores.argmax(-1)[:, None] == labels[None]
        gap = quality[positive][None] - quality[:, None]
        eligible &= gap >= self.min_iou_gap

        # A missing competitor has zero weight. Each object contributes at most once.
        competitors = scores[:, labels].masked_fill(~eligible, -torch.inf).argmax(0)
        weight = (quality[positive] - quality[competitors]).masked_fill(~eligible.any(0), 0.0)
        return competitors, weight

    def _ranking_loss(self, boxes, scores, gt_boxes, gt_cls, gt_groups, matches):
        scores = scores.float()
        total = scores.sum() * 0.0
        count = scores.new_zeros(())
        offset = 0
        for image, (num_gt, (src, dst)) in enumerate(zip(gt_groups, matches)):
            image_gt = gt_boxes[offset:offset + num_gt]
            target = dst.to(scores.device) - offset
            offset += num_gt
            if not len(src) or len(src) == scores.shape[1]:
                continue
            positive = src.to(scores.device)
            labels = gt_cls[dst.to(scores.device)]
            competitors, gap = self._mine(boxes[image], scores[image], image_gt, positive, target, labels)
            difference = scores[image, competitors, labels] - scores[image, positive, labels]
            total = total + (gap * F.softplus(difference + gap)).sum()
            count = count + (gap > 0).sum()
        return total / count.clamp_min(1)
