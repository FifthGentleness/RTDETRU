# Ultralytics YOLO, AGPL-3.0 license
"""Single-device Dome-DETR audit under the local VisDrone evaluation protocol.

Run from the project root with the external teacher's Python environment:
python tools/kd/audit_teacher.py --config ultralytics/cfg/kd/a_dome.yaml --device cuda:0 --output runs/kd/dome_audit.json
This does not instantiate the student or write a training cache.
"""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
# Share the cache generator's image/label pipeline without importing Ultralytics.
sys.path.insert(0, str(ROOT / "ultralytics/models/rtdetr"))
from kd import cache, config, dome


def _val_paths(data_path):
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
    if tuple(names) != dome.VISDRONE_NAMES or data.get("nc", len(names)) != len(names):
        raise ValueError("dataset names must match the ten VisDrone categories in official order")
    base = ROOT / data["path"] if data.get("path") else data_path.parent
    val = base / data["val"]
    if not val.is_dir() or val.parent.name != "images":
        raise ValueError(f"Expected a VisDrone images/val directory, got {val}")
    return val, cache.image_paths(val)


def _xyxy(boxes):
    center, half = boxes[:, :2], boxes[:, 2:] * 0.5
    return np.column_stack((center - half, center + half))


def _ious(gt, boxes, wh, imgsz):
    """Map normalized xywh to source pixels as in RTDETRValidator.update_metrics."""
    scale = np.asarray(wh * 2, dtype=np.float32)
    a = _xyxy(gt[:, 1:])[:, None] * scale
    b = _xyxy(boxes * imgsz)[None] * (scale / imgsz)
    intersection = (np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).clip(0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - intersection
    return intersection / (union + 1e-7)


def _match(same_class_iou):
    """Mirror BaseValidator.match_predictions, including its detection-first unique ordering."""
    result = np.zeros((same_class_iou.shape[1], 10), bool)
    for k, thr in enumerate(torch.linspace(0.5, 0.95, 10).tolist()):
        pairs = np.argwhere(same_class_iou >= thr)
        if len(pairs):
            pairs = pairs[same_class_iou[tuple(pairs.T)].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
            result[pairs[:, 1], k] = True
    return result


def _average_precision(tp, scores, labels, truth):
    """Compute the project's 101-point precision-envelope integral, not official challenge AP."""
    order = np.argsort(-scores)
    categories, counts = np.unique(truth.astype(int), return_counts=True)
    if not len(categories):
        raise ValueError("Audit contains no GT instances")
    ap = np.zeros((len(categories), 10))
    for row, (cls, count) in enumerate(zip(categories, counts)):
        indices = order[labels[order] == cls]
        if not len(indices):
            continue
        hits = tp[indices].cumsum(0)
        recall = hits / count
        precision = hits / np.arange(1, len(indices) + 1)[:, None]
        for k in range(10):
            r = np.r_[0., recall[:, k], 1.]
            p = np.maximum.accumulate(np.r_[1., precision[:, k], 0.][::-1])[::-1]
            values = np.interp(np.linspace(0, 1, 101), r, p)
            ap[row, k] = ((values[:-1] + values[1:]) / 2).mean()
    return {"ap50": float(ap[:, 0].mean()), "ap75": float(ap[:, 5].mean()), "ap50_95": float(ap.mean()),
            "ap50_95_by_class": {dome.VISDRONE_NAMES[c]: float(a.mean()) for c, a in zip(categories, ap)}}


def _coverage(gt, iou, same_class, student_size):
    wh = gt[:, 3:] * student_size
    small = wh.prod(1) < 32 ** 2
    cells = np.floor(gt[:, 1:3] * (student_size // 8))
    _, ids, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    masks = {"all": np.ones(len(gt), bool), "small": small, "short_lt8_small": small & (wh.min(1) < 8),
             "dense_small": small & (len(gt) >= 100), "same_cell_small": small & (counts[ids.ravel()] > 1)}
    hits, correct = (iou >= .75).any(1), (same_class >= .75).any(1)
    return {key: np.array([m.sum(), hits[m].sum(), correct[m].sum()]) for key, m in masks.items()}


@torch.no_grad()
def evaluate(teacher, folder, paths, student_size=640):
    """Evaluate up to 300 detections per image. Coverage is also reported for all valid queries."""
    stats, lengths, coverage = [], [], {"top300": {}, "full": {}}
    for path in paths:
        raw, rows, _ = cache.sample(folder, path, len(dome.VISDRONE_NAMES))
        with Image.open(BytesIO(raw)) as im:
            wh = im.size
        image, rows = cache.view(raw, rows, teacher.imgsz, False)
        gt = rows.numpy()
        prediction = teacher(image.float().div_(255).unsqueeze(0))
        del prediction["p2"]
        boxes, scores, labels = (v.cpu().numpy() for v in dome.top_predictions(prediction))
        lengths.append(len(prediction["boxes"]))
        for name, b, classes in (("top300", boxes, labels),
                                 ("full", prediction["boxes"].cpu().numpy(),
                                  prediction["logits"].argmax(-1).cpu().numpy())):
            iou = _ious(gt, b, wh, teacher.imgsz)
            same = iou * (gt[:, :1] == classes)
            if name == "top300":
                stats.append((_match(same), scores, labels, gt[:, 0]))
            for key, counts in _coverage(gt, iou, same, student_size).items():
                coverage[name][key] = coverage[name].get(key, 0) + counts
    for groups in coverage.values():
        for key, (n, hits, cls) in groups.items():
            groups[key] = {"gt": int(n), "geometry_r75": float(hits / n) if n else None,
                           "same_class_r75": float(cls / n) if n else None}
    metrics = _average_precision(*(np.concatenate(parts) for parts in zip(*stats)))
    return {"images": len(lengths), "instances": coverage["top300"]["all"]["gt"],
            "valid_queries": {"min": min(lengths), "max": max(lengths), "median": float(np.median(lengths))},
            "top300": metrics, "coverage": coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Project route A YAML")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Optional smoke-test image count")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error("--output already exists, use a new report path")
    config_path = ROOT / args.config
    cfg = config.load_config(config_path)
    if cfg["route"] != "A":
        parser.error("The Dome-DETR audit requires the route A configuration")
    t = cfg["teacher"]
    folder, paths = _val_paths(ROOT / cfg["data"])
    model_cfg = Path(t["config"])
    if (ROOT / model_cfg).is_file():
        model_cfg = ROOT / model_cfg
    teacher = dome.DomeTeacher(ROOT / t["repo"], model_cfg, ROOT / t["weights"], args.device,
                               class_ids=t["class_ids"], imgsz=t["imgsz"])
    result = evaluate(teacher, folder, paths[:args.limit], cfg["imgsz"])
    result["protocol"] = {
        "split": "val", "total_images": len(paths), "complete": result["images"] == len(paths),
        "teacher_size": teacher.imgsz, "student_grouping_size": cfg["imgsz"], "device": args.device,
        "class_ids": teacher.class_ids, "names": dome.VISDRONE_NAMES, "max_det": 300, "metrics_unit": "fraction",
        "preprocessing": "opencv-linear-rgb-stretch", "evaluation": "local RTDETRValidator protocol",
        "weights": str(teacher.weights), "weights_sha256": config.sha256(teacher.weights),
        "teacher_yaml": str(teacher.config), "teacher_yaml_sha256": config.sha256(teacher.config),
        "kd_config": str(config_path), "kd_config_sha256": config.sha256(config_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
