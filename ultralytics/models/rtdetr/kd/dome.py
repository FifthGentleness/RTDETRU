# Ultralytics YOLO, AGPL-3.0 license
"""Offline bridge for the official RicePasteM/Dome-DETR VisDrone model.

This file deliberately has no dependency on Ultralytics. It can be imported
directly from a separate Python environment containing the official repo's
dependencies. The repo and its YAML must be trusted local files.
"""

import importlib
import operator
import sys
from collections.abc import Mapping
from pathlib import Path

import torch

VISDRONE_NAMES = (
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor",
)


def _load_dome_config(repo, config):
    """Use the supplied checkout, refusing an already imported, unrelated top-level src package."""
    repo = Path(repo).expanduser().resolve()
    if not (repo / "src/core/__init__.py").is_file():
        raise FileNotFoundError(f"Expected an official Dome-DETR checkout with src/core under {repo}")
    path = Path(config).expanduser()
    if not path.is_absolute() and not path.is_file():
        path = repo / path
    path = path.resolve(strict=True)
    if "src" in sys.modules:
        loaded = getattr(sys.modules["src"], "__file__", None)
        if not loaded or Path(loaded).resolve().parent != repo / "src":
            raise RuntimeError("Another 'src' package is active. Use a separate process for Dome-DETR.")

    # The official code imports both src.* and tools.* as top-level modules.
    sys.path.insert(0, str(repo))
    try:
        core = importlib.import_module("src.core")
        if Path(core.__file__).resolve().parent != repo / "src/core":
            raise RuntimeError(f"Unexpected Dome-DETR import location: {core.__file__}")
        return core.YAMLConfig(str(path)), path
    finally:
        sys.path.remove(str(repo))


def _state_dict(checkpoint):
    """Resolve the official EMA snapshot, training snapshot or a bare state dict."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Dome-DETR requires a state dict checkpoint")
    if checkpoint.get("ema") is not None:
        state = checkpoint["ema"]
        if isinstance(state, Mapping) and "module" in state:
            state = state["module"]
    else:
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, Mapping) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Expected EMA module/model tensors in the Dome-DETR checkpoint")
    if all(k.startswith("module.") for k in state):
        return {k[7:]: v for k, v in state.items()}
    return state


class DomeTeacher:
    """Frozen, single-image teacher. Output boxes and raw logits are in native query order."""

    def __init__(self, repo, config, weights, device, *, class_ids, imgsz=800):
        # Official visdrone2coco.py keeps VisDrone category ids unchanged.
        # Channel 0 is the ignore region and 11 is 'others'. Neither is a class here.
        self.class_ids = tuple(class_ids)
        if any(type(i) is not int for i in self.class_ids) or self.class_ids != tuple(range(1, 11)):
            raise ValueError("For the official VisDrone teacher class_ids must be [1, 2, ..., 10] in dataset order")
        self.imgsz = imgsz
        self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
        self.weights = Path(weights).expanduser().resolve(strict=True)
        cfg, self.config = _load_dome_config(repo, config)
        settings = cfg.yaml_cfg
        if (settings.get("model") != "DOME" or settings.get("num_classes") != 12
                or settings.get("remap_mscoco_category") is not False or settings.get("use_focal_loss") is not True):
            raise ValueError("Expected official 12-channel VisDrone DOME with no category remapping and sigmoid scores")
        if settings.get("eval_spatial_size") != [imgsz, imgsz]:
            raise ValueError("Teacher imgsz must match Dome-DETR eval_spatial_size and its precomputed anchors")
        if 4 not in settings.get("DomeTransformer", {}).get("feat_strides", []):
            raise ValueError("Dome-DETR must expose a stride-4 encoder feature")
        # A full checkpoint supersedes backbone pretraining. Disable auto-download
        # before YAMLConfig lazily instantiates its model.
        settings["HGNetv2"]["pretrained"] = False
        model = cfg.model
        state = _state_dict(torch.load(self.weights, map_location="cpu", weights_only=True))
        model.load_state_dict(state, strict=True)
        self.model = model.eval().requires_grad_(False).to(self.device)

    @torch.no_grad()
    def __call__(self, images):
        if images.shape != (1, 3, self.imgsz, self.imgsz) or not torch.is_floating_point(images):
            raise ValueError(f"Expected a single RGB float image [1, 3, {self.imgsz}, {self.imgsz}]")
        if not ((images >= 0) & (images <= 1)).all():
            raise ValueError("Dome-DETR inputs must be RGB in [0, 1]")
        features = []

        def capture(_decoder, inputs):
            # Official DOME forwards the raw HybridEncoder dict to its decoder
            # and drops 'feats' from its final output. Identify P2 by actual stride.
            for f in inputs[0]["feats"]:
                if f.ndim == 4 and f.shape[0] == 1 and f.shape[2:] == (self.imgsz // 4,) * 2:
                    features.append(f[0])

        with self.model.decoder.register_forward_pre_hook(capture):
            out = self.model(images.to(self.device, dtype=torch.float32))
        if len(features) != 1:
            raise ValueError(f"Expected exactly one stride-4 encoder feature, got {len(features)}")

        boxes, logits = out["pred_boxes"], out["pred_logits"]
        if boxes.ndim != 3 or boxes.shape[0] != 1 or boxes.shape[-1] != 4 or logits.shape != (*boxes.shape[:2], 12):
            raise ValueError("Unexpected Dome-DETR output, expected [1, Q, 4] boxes and [1, Q, 12] logits")
        nums = out.get("batch_queries_num")
        if nums is None or len(nums) != 1:
            raise ValueError("Dome-DETR must expose batch_queries_num to exclude padded predictions")
        n = operator.index(nums[0])
        if not 0 <= n <= boxes.shape[1]:
            raise ValueError(f"Invalid number of valid Dome-DETR queries: {n}")
        result = {"boxes": boxes[0, :n], "logits": logits[0, :n, list(self.class_ids)], "p2": features[0]}
        if any(not torch.isfinite(t).all() for t in result.values()):
            raise ValueError("Non-finite Dome-DETR teacher output")
        return result


def top_predictions(prediction, limit=300):
    """Keep one class per query, with no NMS, confidence filter or duplicate padding."""
    if not 0 < limit <= 300:
        raise ValueError("The evaluation budget must be between 1 and 300")
    scores, labels = prediction["logits"].sigmoid().max(dim=-1)
    idx = scores.argsort(descending=True)[:limit]
    return prediction["boxes"][idx], scores[idx], labels[idx]
