"""Late marginal coverage loss for FSV7's native RT-DETR outputs."""

import math
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F

from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy


class RTDETRDetectionLossLateMarginalCoverage(RTDETRDetectionLoss):
    """Train useful box edges and improve encoder proposal coverage late in training."""

    innovation_schedule = True
    thresholds = (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
    # For each edge, list the subsets that don't include it, in ascending bitmask order.
    _without_edge = tuple(tuple(mask for mask in range(16) if not mask & (1 << edge))
                          for edge in range(4))
    _shapley_weights = tuple(0.25 if (mask & 7) in (0, 7) else 1.0 / 12 for mask in range(8))

    def __init__(self, *args, ramp_epochs=(120, 215), final_edge_gain=1.0, encoder_edge_gain=0.50,
                 reserve_gain=0.65, edge_step_px=0.5, reserve_size=512, max_promotions=12, **kwargs):
        kwargs.setdefault('use_vfl', True)
        super().__init__(*args, **kwargs)
        if not all(math.isfinite(gain) and gain >= 0 for gain in (final_edge_gain, encoder_edge_gain, reserve_gain)):
            raise ValueError('Late marginal coverage gains must be finite and non-negative')
        start, end = ramp_epochs
        if not (int(start) == start and int(end) == end and 0 <= start < end):
            raise ValueError('ramp_epochs must contain increasing non-negative integer epochs')
        if not (math.isfinite(edge_step_px) and edge_step_px > 0):
            raise ValueError('edge_step_px must be finite and positive')
        if not all(int(n) == n and n >= 1 for n in (reserve_size, max_promotions)):
            raise ValueError('reserve_size and max_promotions must be positive integers')
        if encoder_edge_gain and (not self.aux_loss or self.use_uni_match):
            raise ValueError('Encoder edge supervision requires independent encoder auxiliary matching')
        self.ramp_epochs = (int(start), int(end))
        self.final_edge_gain = float(final_edge_gain)
        self.encoder_edge_gain = float(encoder_edge_gain)
        self.reserve_gain = float(reserve_gain)
        self.edge_step_px = float(edge_step_px)
        self.reserve_size, self.max_promotions = int(reserve_size), int(max_promotions)
        self._ramp = 0.0

    def set_epoch(self, epoch, total_epochs=0):
        start, end = self.ramp_epochs
        progress = min(1.0, max(0.0, (epoch + 1 - start) / (end - start)))
        self._ramp = progress * progress * (3.0 - 2.0 * progress)

    @property
    def needs_encoder_pool(self):
        return bool(self.reserve_gain and self._ramp and self.training and torch.is_grad_enabled())

    @contextmanager
    def capture_encoder(self, head):
        """Read the native pre-TopK inputs and logits from a single training forward."""
        pool = {'head': head}

        def capture_scores(_module, args, output):
            pool.update(features=args[0].detach(), logits=output)

        def capture_shapes(_module, args):
            pool.update(shapes=args[3], anchor_dtype=args[2].dtype)

        with ExitStack() as stack:
            stack.callback(head.enc_score_head.register_forward_hook(capture_scores).remove)
            stack.callback(head.decoder.register_forward_pre_hook(capture_shapes).remove)
            yield pool

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None, encoder_pool=None):
        active = self._ramp and self.training and torch.is_grad_enabled() and len(batch['bboxes'])
        if not active or not (self.final_edge_gain or self.encoder_edge_gain or self.reserve_gain):
            return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        boxes, scores = preds
        if self.encoder_edge_gain and len(boxes) < 2:
            raise ValueError('Encoder edge supervision requires the prepended native encoder boxes')
        if self.reserve_gain and encoder_pool is None:
            raise RuntimeError('Active reserve supervision needs the live encoder pool from model.loss(batch)')

        matches = []

        def capture_match(_module, _args, output):
            # The native criterion matches the final layer first, then the encoder.
            # DN matches are supplied directly to the criterion.
            if len(matches) < 2:
                matches.append(output)

        with ExitStack() as stack:
            if self.final_edge_gain or self.encoder_edge_gain:
                stack.callback(self.matcher.register_forward_hook(capture_match).remove)
            losses = super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

        gt = batch['bboxes'].detach().float()
        height, width = batch['image_hw']
        scale = gt.new_tensor((width, height, width, height))
        if self.final_edge_gain:
            losses['loss_lmc_final_edges'] = (
                self._ramp * self.final_edge_gain * self._edge_loss(boxes[-1], gt, matches[0], scale)
            )
        if self.encoder_edge_gain:
            losses['loss_lmc_encoder_edges'] = (
                self._ramp * self.encoder_edge_gain * self._edge_loss(boxes[0], gt, matches[1], scale)
            )
        if self.reserve_gain:
            losses['loss_lmc_reserve'] = (
                self._ramp * self.reserve_gain
                * self._reserve_loss(boxes[0], scores[0], boxes[-1], gt, batch, encoder_pool)
            )
        return losses

    def _utility(self, iou):
        thresholds = iou.new_tensor(self.thresholds)
        return ((iou.unsqueeze(-1) - thresholds) / 0.045).sigmoid().mean(dim=-1)

    @staticmethod
    def _size_weight(short_and_long):
        side = short_and_long.prod(dim=-1).clamp_min(0).sqrt()
        return ((48.0 - side) / 16.0).clamp(0, 1)

    @torch.no_grad()
    def _edge_weights(self, pred, gt, size_weight):
        """Attribute the gain from moving four edges up to half a pixel toward GT."""
        current_iou = bbox_iou(pred, gt, xywh=False).flatten()
        subset = torch.arange(16, device=pred.device)
        edge_bits = 1 << torch.arange(4, device=pred.device)
        moves = (gt - pred).clamp(-self.edge_step_px, self.edge_step_px)
        shifted = pred[:, None] + moves[:, None] * ((subset[:, None] & edge_bits) != 0)
        iou = bbox_iou(shifted, gt[:, None], xywh=False).squeeze(-1)
        utility = self._utility(iou)
        without = subset.new_tensor(self._without_edge)
        with_edge = without | edge_bits[:, None]
        # Exact Shapley weights for four edges. The credits sum to the true
        # joint utility increase and share gains that need multiple edges.
        marginal = utility[:, with_edge] - utility[:, without]
        weights = (marginal * utility.new_tensor(self._shapley_weights)).sum(dim=-1).clamp_min(0)
        overlap_gate = ((current_iou - 0.40) / 0.15).clamp(0, 1)
        return weights * (size_weight * overlap_gate)[:, None]

    def _edge_loss(self, pred_boxes, gt_boxes, matches, scale):
        matches = [(src.to(gt_boxes.device), dst.to(gt_boxes.device)) for src, dst in matches]
        indices, target = self._get_index(matches)
        pred = xywh2xyxy(pred_boxes[indices].float()) * scale
        gt = xywh2xyxy(gt_boxes[target]) * scale
        gt_sides = gt_boxes[target, 2:] * scale[2:]
        # A half-pixel change is much larger relative to the shortest tiny boxes.
        short_weight = (gt_sides.amin(dim=-1) / 8.0).clamp(0, 1).square()
        size_weight = self._size_weight(gt_sides) * short_weight
        weights = self._edge_weights(pred.detach(), gt, size_weight)
        # The marginal credit allocates the gradient. Smooth L1 caps the
        # derivative with respect to each pixel edge at 1/2 before weighting.
        residual = (pred - gt) / 2.0
        edge_cost = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.5, reduction='none')
        return (weights * edge_cost).sum() / max(len(target), 1)

    @torch.no_grad()
    def _reserve_pairs(self, top_boxes, final_boxes, reserve_boxes, valid, gt, size_weight, reserve_gap, top_logits):
        """Find exclusive new coverage and pair promotions with low-overlap slots."""
        top_iou = bbox_iou(top_boxes[:, None], gt[None]).squeeze(-1)
        final_iou = bbox_iou(final_boxes[:, None], gt[None]).squeeze(-1)
        reserve_iou = bbox_iou(reserve_boxes[:, None], gt[None]).squeeze(-1)
        best_top = top_iou.amax(dim=0)
        best_final = final_iou.amax(dim=0)
        # A raised logit enters at the bottom of the actual TopK. Use only
        # the low-score tail below every protected slot, including score ties
        # and weak encoder proposals that already recover after decoding.
        clear = (top_iou.amax(dim=1) <= 0.30) & (final_iou.amax(dim=1) < 0.50)
        protected_floor = top_logits.masked_fill(clear, torch.inf).amin()
        opponents = torch.where(clear & (top_logits < protected_floor))[0]
        opponents = opponents[top_logits[opponents].argsort(stable=True)[:self.max_promotions]]
        quality, owner = reserve_iou.topk(min(2, len(gt)), dim=1)
        best, owner = quality[:, 0], owner[:, 0]
        second = quality[:, 1] if len(gt) > 1 else 0.0
        previous = best_top[owner]
        worthwhile = valid & (size_weight[owner] > 0) & (best >= 0.60) & (best - second >= 0.06)
        worthwhile &= (best - previous >= 0.08) & (previous < 0.80) & (best_final[owner] < 0.75)
        gain = (self._utility(best) - self._utility(previous)) * size_weight[owner]
        # A nearby reserve logit is easier to bring into the fixed query budget.
        priority = gain / (1.0 + reserve_gap)
        choices = torch.full_like(reserve_iou, -torch.inf)
        choices.scatter_(1, owner[:, None], priority.masked_fill(~worthwhile, -torch.inf)[:, None])
        best_priority, reserve_row = choices.max(dim=0)
        order = best_priority.argsort(descending=True, stable=True)[:len(opponents)]
        keep = best_priority[order].isfinite()
        row = reserve_row[order[keep]]
        return row, owner[row], opponents[:len(order)][keep], gain[row]

    def _reserve_loss(self, top_boxes, top_scores, final_boxes, gt_boxes, batch, pool):
        head, features, logits = (pool[key] for key in ('head', 'features', 'logits'))
        with torch.no_grad():
            anchors, anchor_valid = head._generate_anchors(pool['shapes'], dtype=pool['anchor_dtype'],
                                                            device=features.device)
            rank = logits.detach().max(dim=-1).values
            # Use the exact native TopK call before excluding those rows from the reserve.
            top = torch.topk(rank, top_boxes.shape[1], dim=1).indices
            available = rank.masked_fill(~anchor_valid[0, :, 0], -torch.inf)
            available.scatter_(1, top, -torch.inf)
            values, ids = torch.topk(available, min(self.reserve_size, rank.shape[1]), dim=1)
            image_idx = torch.arange(len(ids), device=ids.device)[:, None]
            reserve = (head.enc_bbox_head(features[image_idx, ids]) + anchors[0, ids]).sigmoid().float()
            cutoff_gap = (rank.gather(1, top).amin(dim=1, keepdim=True) - values).float().clamp_min(0)

        height, width = batch['image_hw']
        size_weight = self._size_weight(gt_boxes[:, 2:] * gt_boxes.new_tensor((width, height)))
        cost = logits.new_zeros((), dtype=torch.float32)
        budget = 0
        offset = 0
        for image, count in enumerate(batch['gt_groups']):
            if not count:
                continue
            target = slice(offset, offset + count)
            gt, classes = gt_boxes[target], batch['cls'][target]
            top_logits = top_scores[image].detach().float().amax(dim=-1)
            row, owner, opponent, weight = self._reserve_pairs(
                top_boxes[image].detach().float(), final_boxes[image].detach().float(),
                reserve[image], values[image].isfinite(), gt,
                size_weight[target], cutoff_gap[image], top_logits,
            )
            z = logits[image, ids[image, row], classes[owner]].float()
            gap = (top_logits[opponent] + 0.10 - z).clamp_min(0)
            cost = cost + (weight * F.smooth_l1_loss(gap, torch.zeros_like(gap), beta=0.5, reduction='none')).sum()
            budget += min(count, self.max_promotions)
            offset += count
        return cost / max(budget, 1)
