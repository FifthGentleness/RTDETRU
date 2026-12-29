"""Versioned numeric caches. No Ultralytics import: the external teacher can run separately."""

import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml

from .config import sha256

# Only options affecting the teacher-side tensors enter the cache identity.
BUILD_PARAMS = {"A": ("radius", "min_distance", "small_size", "phase_temperature"),
                "B": ("grid", "context", "spatial_temperature"), "C": ("max_gt", "jitter"), "D": ()}


def dataset_info(cfg):
    """VisDrone layout: one train image directory, parallel five-column YOLO labels."""
    path = Path(cfg["data"]).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if len(names) != data.get("nc", len(names)) or len(set(names)) != len(names):
        raise ValueError("Invalid dataset category list")
    if cfg["route"] == "A":
        from .dome import VISDRONE_NAMES
        if tuple(names) != VISDRONE_NAMES:
            raise ValueError("Dome-DETR expects the original VisDrone order of ten classes")
    root = Path(data.get("path") or path.parent)
    folder = (root / data["train"]).resolve()
    if not folder.is_dir() or folder.parent.name != "images":
        raise ValueError(f"Use a single .../images/train directory, got {folder}")
    if any((root / data[key]).resolve() == folder for key in ("val", "test") if data.get(key)):
        raise ValueError("Training and evaluation directories overlap")
    return folder, names


def image_paths(folder):
    paths = sorted(f for f in folder.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        raise FileNotFoundError(f"No training images in {folder}")
    return paths


def views(cfg):
    p = cfg["flip_probability"]
    return ([False] if p < 1 else []) + ([True] if p > 0 else [])


def sample(folder, path, nc):
    """Read bytes once. The digest binds both original image content and stable GT row order."""
    rel = path.relative_to(folder)
    label_path = (folder.parent.parent / "labels" / folder.name / rel).with_suffix(".txt")
    raw = path.read_bytes()
    rows = [line.split() for line in label_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if any(len(row) != 5 for row in rows):
        raise ValueError(f"Expected YOLO detection labels in {label_path}")
    gt = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    if not (np.isfinite(gt).all() and (gt >= 0).all() and (gt[:, 1:] <= 1).all()
            and (gt[:, 3:] > 0).all() and (gt[:, 0] < nc).all() and (gt[:, 0] % 1 == 0).all()):
        raise ValueError(f"Invalid YOLO detection labels in {label_path}")
    # Match verify_image_label: preserve original order unless duplicate rows are removed.
    _, keep = np.unique(gt, axis=0, return_index=True)
    if len(keep) < len(gt):
        gt = gt[keep]
    digest = hashlib.sha256(raw)
    digest.update(gt.tobytes())
    return raw, torch.from_numpy(gt), digest.hexdigest()


def cache_sample(folder, path, nc, cfg):
    """Keep ignore regions separate from positive GT rows and bind them to the cache key."""
    raw, gt, digest = sample(folder, path, nc)
    if cfg["route"] != "D" or cfg.get("ignore_dir") is None:
        return raw, gt, digest, torch.empty((0, 4))
    from PIL import Image

    source = Path(cfg["ignore_dir"]) / path.relative_to(folder).with_suffix(".txt")
    annotations = source.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        width, height = image.size
    regions = []
    for line in annotations.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = line.strip().split(",")
        if len(row) < 6:
            raise ValueError(f"Expected VisDrone DET annotations in {source}")
        if int(row[5]) != 0:
            continue
        x, y, w, h = map(float, row[:4])
        if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
            raise ValueError(f"Invalid ignore region in {source}")
        left, right = max(x, 0), min(x + w, width)
        top, bottom = max(y, 0), min(y + h, height)
        if left < right and top < bottom:
            regions.append(((left + right) / (2 * width), (top + bottom) / (2 * height),
                            (right - left) / width, (bottom - top) / height))
    digest = hashlib.sha256(digest.encode() + annotations).hexdigest()
    return raw, gt, digest, torch.tensor(regions, dtype=torch.float32).reshape(-1, 4)


def view_rows(gt, flipped):
    rows = gt.clone()
    if flipped:
        rows[:, 1] = 1 - rows[:, 1]
    return rows


def view(raw, gt, size, flipped):
    import cv2

    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode input image")
    rgb = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    if flipped:
        rgb = rgb[:, ::-1]
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))), view_rows(gt, flipped)


@torch.no_grad()
def validate_targets(data, gt, cfg, nc):
    """Check a decoded per-view CPU record against the actual flipped [class, cx, cy, w, h] rows."""
    route, params = cfg["route"], cfg["params"]
    if route not in {"A", "B", "C", "D"}:
        raise ValueError(f"Unknown KD route: {route}")
    if not torch.is_tensor(gt) or gt.ndim != 2 or gt.shape[1] != 5 or not torch.isfinite(gt).all():
        raise ValueError("Expected finite [N,5] GT rows")
    n = len(gt)
    labels, boxes = gt[:, 0], gt[:, 1:]
    if (nc <= 0 or (labels < 0).any() or (labels >= nc).any() or (labels != labels.long()).any()
            or (boxes < 0).any() or (boxes > 1).any() or (boxes[:, 2:] <= 0).any()):
        raise ValueError("Expected valid class IDs and normalized GT boxes")

    def field(key, shape, kind="float"):
        x = data.get(key)
        if not torch.is_tensor(x) or x.shape != shape:
            actual = tuple(x.shape) if torch.is_tensor(x) else "missing"
            raise ValueError(f"{key}: expected shape {shape}, got {actual}")
        if kind == "index":
            if x.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"{key}: expected integer indices")
        elif kind == "mask":
            if x.dtype != torch.bool:
                raise ValueError(f"{key}: expected a boolean mask")
        elif not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f"{key}: expected finite floating point values")
        return x

    def probabilities(key, shape):
        values = field(key, shape)
        if (values < 0).any() or (values > 1).any():
            raise ValueError(f"{key}: expected probabilities in [0,1]")
        return values

    if route == "C":
        # Keep the native RT-DETR import out of the separate Dome environment.
        from .shared_query import shared_references

        refs = shared_references(boxes, max_gt=params["max_gt"], jitter=params["jitter"])
        q, m = len(refs), min(n, params["max_gt"])
        cached = field("shared_refs", (q, 4))
        if not torch.allclose(cached.float(), refs, atol=1e-6, rtol=1e-5):
            raise ValueError("shared_refs: cached queries disagree with this GT view or jitter")
        field("shared_logits", (q, nc))
        field("shared_boxes", (q, 4))
        relations = field("shared_relations", (2, m, m))
        if (relations.abs() > 1.005).any() or not torch.allclose(relations, relations.transpose(-1, -2), atol=1e-4):
            raise ValueError("shared_relations: expected symmetric cosine affinities")
        return

    teacher_boxes = field("boxes", (n, 4))
    logits = field("logits", (n, nc))
    ids = field("query_id", (n,), "index")
    count = 500 if route == "A" else 300  # original checkpoints; newer caches carry the exact per-image count
    if "query_count" in data:
        count = int(field("query_count", (), "index"))
    if count < 0 or (route == "A" and count > 500) or (ids < -1).any() or (ids >= count).any():
        raise ValueError("query_id: expected -1 or a valid unpadded teacher query")
    missing = ids == -1
    matched = ids[~missing]
    if matched.unique().numel() != matched.numel():
        raise ValueError("query_id: a teacher query cannot be assigned to multiple GT rows")
    if teacher_boxes[missing].any() or logits[missing].any():
        raise ValueError("Unmatched teacher boxes and logits must be zero padded")

    if route == "D":
        side = cfg["imgsz"] // 4
        if (field("area_p2", (side, side)) < 0).any():
            raise ValueError("area_p2: expected non-negative RMS values")
        probabilities("contrast_d", (n, 4))
        field("contrast_valid", (n, 4), "mask")
        ignored = data.get("ignore_boxes")
        if not torch.is_tensor(ignored) or ignored.ndim != 2:
            raise ValueError("ignore_boxes: expected normalized boxes")
        if (probabilities("ignore_boxes", (len(ignored), 4))[:, 2:] <= 0).any():
            raise ValueError("ignore_boxes: expected positive widths and heights")
        if (teacher_boxes < 0).any() or (teacher_boxes > 1).any() or (teacher_boxes[~missing, 2:] <= 0).any():
            raise ValueError("boxes: expected normalized predictions of positive size")
        return

    if route == "B":
        for key in ("spatial_p2", "spatial_f3"):
            p = probabilities(key, (n, params["grid"] ** 2))
            if ((p.float().sum(-1) - 1).abs() > 1e-3).any():
                raise ValueError(f"{key}: each local distribution must sum to 1")
        return

    raw = data.get("neighbor_pairs")
    if not torch.is_tensor(raw) or raw.ndim != 2:
        raise ValueError("neighbor_pairs: expected [E,2] indices")
    edges = len(raw)
    pairs = field("neighbor_pairs", (edges, 2), "index")
    if edges > n or (pairs < 0).any() or (pairs >= n).any() or (pairs[:, 0] >= pairs[:, 1]).any():
        raise ValueError("neighbor_pairs: expected canonical GT pairs i < j within this image")
    if (pairs[:, 0] * n + pairs[:, 1]).unique().numel() != edges:
        raise ValueError("neighbor_pairs: duplicate edge")
    points = field("neighbor_points", (edges, 72), "index")
    if (points < -1).any() or (points >= (cfg["imgsz"] // 4) ** 2).any():
        raise ValueError("neighbor_points: invalid stride-4 point index")
    probabilities("neighbor_prob", (edges, 72))
    if "neighbor_valid" in data:
        valid = field("neighbor_valid", (edges, 72), "mask")
        if (valid & (points == -1)).any():
            raise ValueError("neighbor_valid: padded points cannot be active")


def _metadata(cfg, names):
    teacher = cfg["teacher"]
    params = {k: cfg["params"][k] for k in BUILD_PARAMS[cfg["route"]]}
    if cfg["route"] == "D":
        params["ignore_dir"] = cfg.get("ignore_dir")
    return {"schema": 1, "route": cfg["route"], "names": names, "imgsz": cfg["imgsz"],
            "teacher": teacher, "preprocessing": "opencv-linear-rgb-stretch-flip-v1",
            "params": params}


def _atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            writer(file)
        except BaseException:
            file.close()
            tmp.unlink()
            raise
    os.replace(tmp, path)


class Cache:
    """A single directory is bound to one immutable teacher and compatible settings."""

    def __init__(self, cfg, names, create=False):
        self.root = Path(cfg["cache"])
        path = self.root / "manifest.json"
        spec = _metadata(cfg, names)
        weights = Path(cfg["teacher"]["weights"])
        if create or weights.is_file():
            spec["weights_sha256"] = sha256(weights)
        if cfg["route"] == "A":
            yaml_path = Path(cfg["teacher"]["config"])
            if not yaml_path.is_file():
                yaml_path = Path(cfg["teacher"]["repo"]) / yaml_path
            if create or yaml_path.is_file():
                spec["config_sha256"] = sha256(yaml_path)
        if not path.is_file():
            if not create:
                raise FileNotFoundError(f"Missing {path}. Run tools/kd/cache_teacher.py first.")
            _atomic_write(path, lambda f: f.write(json.dumps(spec, indent=2).encode()))
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not meta.get("weights_sha256") or any(meta.get(k) != v for k, v in spec.items()):
            raise ValueError(f"Incompatible teacher/cache settings at {path}. Select a different cache directory.")
        self.metadata = meta
        self.signature = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()

    def path(self, relative, flipped):
        return self.root / relative.parent / f"{relative.name}.{int(flipped)}.npz"

    def key(self, relative, flipped, digest):
        key = [self.signature, relative.as_posix(), bool(flipped), digest]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()

    def write(self, relative, flipped, digest, tensors):
        arrays = {k: v.detach().cpu().numpy() for k, v in tensors.items()}
        if not arrays or not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError(f"Empty or non-finite targets for {relative}")
        key = self.key(relative, flipped, digest)
        _atomic_write(self.path(relative, flipped), lambda f: np.savez_compressed(f, signature=key, **arrays))

    def read(self, relative, flipped, digest):
        path = self.path(relative, flipped)
        with np.load(path, allow_pickle=False) as arrays:
            if str(arrays["signature"]) != self.key(relative, flipped, digest):
                raise ValueError(f"Stale cache or mismatched GT, teacher or view: {path}")
            data = {k: torch.from_numpy(arrays[k]) for k in arrays.files if k != "signature"}
        if not data or not all(torch.isfinite(x).all() for x in data.values()):
            raise ValueError(f"Empty or non-finite cache {path}")
        return data
