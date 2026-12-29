"""Generate one numeric teacher cache per image/view. Run from the project root."""

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
# Allow a separate Dome environment without importing Ultralytics and its CUDA extensions.
sys.path[:0] = [str(ROOT), str(ROOT / "ultralytics/models/rtdetr")]

from kd.alignment import align_teacher
from kd.cache import Cache, cache_sample, dataset_info, image_paths, validate_targets, view, view_rows, views
from kd.config import load_config


def load_teacher(cfg, device, names):
    settings = cfg["teacher"]
    if not Path(settings["weights"]).is_file():
        raise FileNotFoundError(f"Missing teacher weights: {settings['weights']}. Check the selected KD YAML.")
    if cfg["route"] == "A":
        from kd.dome import DomeTeacher
        return DomeTeacher(device=device, **settings)

    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.nn.modules.head import RTDETRDecoder
    teacher, _ = attempt_load_one_weight(settings["weights"], device=device, fuse=False)
    if type(teacher.model[-1]) is not RTDETRDecoder:
        raise TypeError("B/C/D need a native RT-DETR head checkpoint from this repo")
    if [teacher.names[i] for i in range(len(teacher.names))] != names:
        raise ValueError("Teacher and dataset class order must agree")
    if cfg["route"] in {"B", "D"}:
        head = teacher.model[-1]
        if (len(teacher.model) != 25 or teacher.model[17].__class__.__name__ != "CCFFP2V7"
                or head.num_queries != 300 or len(head.dec_score_head) != 3 or head.decoder.eval_idx != 2):
            raise ValueError("B/D need FSV7 with CCFFP2V7 at layer 17 and 300 D3 queries")
    teacher.model[-1].export = False
    return teacher.eval().requires_grad_(False)


@torch.no_grad()
def make_targets(teacher, images, gt, cfg, ignore_boxes=None):
    route, params = cfg["route"], cfg["params"]
    boxes, labels = gt[:, 1:], gt[:, 0].long()
    if route == "C":
        from kd.shared_query import capture_projected, shared_teacher_targets
        head = teacher.model[-1]
        with capture_projected(head) as levels:
            teacher(images)
        return shared_teacher_targets(head, levels, boxes, labels, max_gt=params["max_gt"], jitter=params["jitter"])

    if route == "A":
        from kd.neighbor import neighbor_teacher_targets
        out = teacher(images)
        aligned = align_teacher(out["boxes"], out["logits"], boxes, labels)
        query_count = len(out["boxes"])
        local = neighbor_teacher_targets(out["p2"], boxes, labels, aligned, imgsz=cfg["imgsz"], **params)
    else:
        from kd.spatial import spatial_targets
        features = {}
        def tap(key):
            def capture(module, inputs, output):
                features[key] = output[0]
            return capture
        with teacher.model[2].register_forward_hook(tap("p2")), teacher.model[17].register_forward_hook(tap("f3")):
            _, raw = teacher(images)
        # The first return value is for inference. Only unmodified logits belong in KD.
        query_count = len(raw[0][-1, 0])
        aligned = align_teacher(raw[0][-1, 0], raw[1][-1, 0], boxes, labels)
        if route == "D":
            from kd.area import area_target
            from kd.contrast import contrast_targets
            if ignore_boxes is None:
                ignore_boxes = boxes.new_empty((0, 4))
            local = contrast_targets(features["f3"], boxes, imgsz=cfg["imgsz"], ignore_boxes=ignore_boxes)
            local["area_p2"] = area_target(features["p2"], imgsz=cfg["imgsz"])
            local["ignore_boxes"] = ignore_boxes
        else:
            local = spatial_targets(features, boxes, **params)
    return {**aligned, **local, "query_count": torch.tensor(query_count)}


def generate(cfg, device, limit=None):
    folder, names = dataset_info(cfg)
    images = image_paths(folder)[:limit]
    teacher = load_teacher(cfg, device, names)
    cache = Cache(cfg, names, create=True)
    written = skipped = 0
    for i, path in enumerate(images, 1):
        raw, gt, digest, ignored = cache_sample(folder, path, len(names), cfg)
        rel = path.relative_to(folder)
        for flipped in views(cfg):
            if cache.path(rel, flipped).is_file():
                existing = cache.read(rel, flipped, digest)
                validate_targets(existing, view_rows(gt, flipped), cfg, len(names))
                skipped += 1
                continue
            tensor, rows = view(raw, gt, cfg["teacher"]["imgsz"], flipped)
            ignore_boxes = ignored.to(device, copy=True)
            if flipped:
                ignore_boxes[:, 0] = 1 - ignore_boxes[:, 0]
            targets = make_targets(teacher, tensor[None].to(device).float() / 255., rows.to(device), cfg, ignore_boxes)
            targets = {key: value.cpu() for key, value in targets.items()}
            validate_targets(targets, rows, cfg, len(names))
            cache.write(rel, flipped, digest, targets)
            written += 1
        if i % 100 == 0 or i == len(images):
            print(f"{i}/{len(images)} images, {written} new views, {skipped} verified views", flush=True)
    return written, skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0", help="cpu, cuda:0 or 0")
    parser.add_argument("--limit", type=int, help="Only cache the first N train images, for a smoke check")
    parser.add_argument("--cache", help="Override the cache directory")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(args.config)
    if args.cache:
        config["cache"] = args.cache
    device_name = f"cuda:{args.device}" if args.device.isdigit() else args.device
    generate(config, torch.device(device_name), args.limit)
