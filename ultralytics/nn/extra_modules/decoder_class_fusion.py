# Ultralytics YOLO, AGPL-3.0 license
"""Fuse adjacent decoder classification probabilities for the same query."""

from math import isclose

import torch

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid


class RTDETRDecoderClassFusion(RTDETRDecoder):
    """Pair the selected evaluation layer's boxes with two-layer classification probabilities."""

    def __init__(self, *args, inference_queries=None, output_topk=None, d2_weight=0.5, d3_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        for name, value in (("inference_queries", inference_queries), ("output_topk", output_topk)):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        if self.learnt_init_query and inference_queries not in (None, self.num_queries):
            raise ValueError("inference_queries must match the training query count when using learned queries")
        weights = (d2_weight, d3_weight)
        if not all(type(weight) in (int, float) and 0 <= weight <= 1 for weight in weights):
            raise ValueError("d2_weight and d3_weight must be numbers between 0 and 1")
        if not isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("d2_weight and d3_weight must sum to 1")

        self.inference_queries = inference_queries
        self.output_topk = output_topk
        self.d2_weight = d2_weight
        self.d3_weight = d3_weight

    def _get_inference_decoder_input(self, feats, shapes):
        """Initialize encoder-selected queries with the configured inference budget."""
        num_queries = getattr(self, "inference_queries", None)
        if num_queries is None or self.learnt_init_query:
            return self._get_decoder_input(feats, shapes)

        num_queries = min(num_queries, feats.shape[1])
        anchors, valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = self.enc_output(valid_mask * feats)
        scores = self.enc_score_head(features)
        query_indices = scores.max(dim=-1).values.topk(num_queries, dim=1).indices
        batch_indices = torch.arange(feats.shape[0], device=feats.device)[:, None]
        embeddings = features[batch_indices, query_indices]
        refer_bbox = self.enc_bbox_head(embeddings) + anchors[0, query_indices]
        return embeddings, refer_bbox, refer_bbox.sigmoid(), scores[batch_indices, query_indices]

    def forward(self, x, batch=None):
        if self.training:
            return super().forward(x, batch)

        eval_idx = self.decoder.eval_idx
        # Older serialized heads predate configurable inference and fusion settings.
        output_topk = getattr(self, "output_topk", None)
        feats, shapes = self._get_encoder_input(x)
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_inference_decoder_input(feats, shapes)
        refer_bbox = refer_bbox.sigmoid()
        previous_scores = None
        for i in range(eval_idx + 1):
            query_pos = self.query_pos_head(refer_bbox)
            embed = self.decoder.layers[i](embed, refer_bbox, feats, shapes, query_pos=query_pos)
            refer_bbox = (self.dec_bbox_head[i](embed) + inverse_sigmoid(refer_bbox)).sigmoid()
            if i == eval_idx - 1:
                previous_scores = self.dec_score_head[i](embed)

        final_scores = self.dec_score_head[eval_idx](embed)
        boxes, probabilities = refer_bbox, final_scores.sigmoid()
        if output_topk is not None and output_topk < boxes.shape[1]:
            # Select candidates by the final layer's scores before applying fusion.
            order = probabilities.amax(dim=-1).argsort(dim=1, descending=True)
            indices = order[:, :output_topk].unsqueeze(-1)
            boxes = boxes.gather(1, indices.expand(-1, -1, boxes.shape[-1]))
            class_indices = indices.expand(-1, -1, self.nc)
            probabilities = probabilities.gather(1, class_indices)
            if previous_scores is not None:
                previous_scores = previous_scores.gather(1, class_indices)

        if previous_scores is not None:
            probabilities = (
                getattr(self, "d2_weight", 0.5) * previous_scores.sigmoid()
                + getattr(self, "d3_weight", 0.5) * probabilities
            )
        predictions = torch.cat((boxes, probabilities), dim=-1)
        if self.export:
            return predictions

        # Validation loss uses uncropped decoder and encoder predictions.
        return predictions, (refer_bbox.unsqueeze(0), final_scores.unsqueeze(0), enc_bboxes, enc_scores, None)
