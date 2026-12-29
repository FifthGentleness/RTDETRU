"""Area-specific AP/AR for the local YOLO validation labels. No COCO annotations required."""

import numpy as np


class SmallObjects:
    """101-point interpolation, ten IoUs, 100 predictions per image/category, no crowd labels."""

    def __init__(self):
        self.gt = {}
        self.records = {}
        self.thresholds = np.linspace(.5, .95, 10)

    @staticmethod
    def _area(box):
        return np.maximum(0, box[:, 2:4] - box[:, :2]).prod(axis=1)

    def add(self, gt, pred):
        """One image, native pixels. GT is [class, xyxy], predictions are [xyxy, score, class]."""
        for cls in np.union1d(gt[:, 0], pred[:, 5]):
            boxes = gt[gt[:, 0] == cls, 1:5].astype(float)
            det = pred[pred[:, 5] == cls].astype(float)
            det = det[np.argsort(-det[:, 4], kind="stable")[:100]]
            area, da = self._area(boxes), self._area(det)
            small = area <= 32**2
            self.gt[cls] = self.gt.get(cls, 0) + int(small.sum())
            if not len(det):
                continue
            # Unmatched out-of-area predictions are ignored. A detection matching
            # an in-range GT still counts, even when the detection itself is larger.
            hits = np.zeros((len(det), 10), dtype=np.int8)
            hits[da > 32**2] = -1
            if len(boxes):
                lo = np.maximum(det[:, None, :2], boxes[None, :, :2])
                hi = np.minimum(det[:, None, 2:4], boxes[None, :, 2:4])
                inter = np.maximum(0, hi - lo).prod(2)
                iou = inter / np.maximum(da[:, None] + area[None] - inter, 1e-12)
                used = np.zeros((10, len(boxes)), dtype=bool)
                for i in np.flatnonzero(iou.max(1) >= .5):
                    eligible = (iou[i] >= self.thresholds[:, None]) & ~used
                    # Prefer a regular GT over an ignored, larger one. Break ties
                    # by the last GT, as in the COCO greedy matcher.
                    scores = np.where(eligible, iou[i] + 2 * small, -1.)
                    rows = np.flatnonzero(eligible.any(1))
                    col = len(boxes) - 1 - scores[rows, ::-1].argmax(1)
                    used[rows, col] = True
                    hits[i, rows] = np.where(small[col], 1, -1)
            self.records.setdefault(cls, []).append((det[:, 4], hits))

    def result(self):
        aps, ars = [], []
        for cls, total in self.gt.items():
            if not total:
                continue
            parts = self.records.get(cls)
            if not parts:
                # Missed categories must get the same ten IoU slots as detected ones.
                aps.extend([0.] * len(self.thresholds))
                ars.extend([0.] * len(self.thresholds))
                continue
            scores, hits = (np.concatenate(v) for v in zip(*parts))
            hits = hits[np.argsort(-scores, kind="stable")]
            tp = (hits == 1).cumsum(0)
            precision = tp / np.maximum((hits >= 0).cumsum(0), 1)
            precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            recalls = tp / total
            samples = np.linspace(0, 1, 101)
            for recall, p in zip(recalls.T, precision.T):
                aps.append(np.r_[p, 0.][np.searchsorted(recall, samples)].mean())
                ars.append(recall[-1])
        return dict(ap_small=float(np.mean(aps)) if aps else None,
                    ar_small=float(np.mean(ars)) if ars else None, small_instances=sum(self.gt.values()))
