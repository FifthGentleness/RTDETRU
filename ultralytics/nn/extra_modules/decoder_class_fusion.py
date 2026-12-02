# Ultralytics YOLO, AGPL-3.0 license
"""Average adjacent decoder classification probabilities for the same query."""

import torch

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid


class RTDETRDecoderClassFusion(RTDETRDecoder):
    """Pair the selected evaluation layer's boxes with two-layer classification probabilities."""

    def forward(self, x, batch=None):
        eval_idx = self.decoder.eval_idx
        if self.training or eval_idx == 0:
            return super().forward(x, batch)

        feats, shapes = self._get_encoder_input(x)
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes)
        refer_bbox = refer_bbox.sigmoid()
        for i in range(eval_idx + 1):
            query_pos = self.query_pos_head(refer_bbox)
            embed = self.decoder.layers[i](embed, refer_bbox, feats, shapes, query_pos=query_pos)
            refer_bbox = (self.dec_bbox_head[i](embed) + inverse_sigmoid(refer_bbox)).sigmoid()
            if i == eval_idx - 1:
                previous_scores = self.dec_score_head[i](embed)

        final_scores = self.dec_score_head[eval_idx](embed)
        probabilities = (previous_scores.sigmoid() + final_scores.sigmoid()) * 0.5
        predictions = torch.cat((refer_bbox, probabilities), dim=-1)
        if self.export:
            return predictions

        # The validator's loss uses the selected layer's original logits.
        return predictions, (refer_bbox.unsqueeze(0), final_scores.unsqueeze(0), enc_bboxes, enc_scores, None)
