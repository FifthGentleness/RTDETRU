"""Validated research settings. Paths in the YAMLs are relative to the project root."""

import hashlib
import math
from pathlib import Path

import yaml


GAIN_KEYS = {"A": {"phase", "gap", "cls"}, "B": {"p2", "f3", "cls", "box"},
             "C": {"query_cls", "query_box", "region"}, "D": {"area", "contrast", "cls", "box"}}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    with Path(path).open(encoding="utf-8") as src:
        cfg = yaml.safe_load(src)
    route = cfg["route"]
    if route not in GAIN_KEYS or set(cfg["gains"]) != GAIN_KEYS[route]:
        raise ValueError("Unexpected KD route or gain names")
    if any(not math.isfinite(v) or v < 0 for v in cfg["gains"].values()):
        raise ValueError("KD gains must be finite and non-negative")
    for size in (cfg["imgsz"], cfg["teacher"]["imgsz"]):
        if not isinstance(size, int) or size < 32 or size % 32:
            raise ValueError("Input sizes must be positive multiples of 32")
    if route == "B" and cfg["teacher"]["imgsz"] <= cfg["imgsz"]:
        raise ValueError("Route B requires a higher-resolution teacher")
    if route == "D":
        params = cfg["params"]
        if set(params) != {"fusion_alpha", "shift_px", "context_weight"}:
            raise ValueError("Route D needs fusion_alpha, shift_px and context_weight")
        if not (0 <= params["fusion_alpha"] < 1 and 0 <= params["context_weight"] <= 1
                and math.isfinite(params["shift_px"]) and params["shift_px"] >= 0):
            raise ValueError("Invalid fusion_alpha, context_weight or shift_px for route D")
        if cfg.get("ignore_dir") is not None and not (isinstance(cfg["ignore_dir"], str) and cfg["ignore_dir"]):
            raise ValueError("ignore_dir should be null or a VisDrone annotations directory")
    if not 0 <= cfg["flip_probability"] <= 1:
        raise ValueError("flip_probability must be in [0, 1]")
    sched = cfg["schedule"]
    if set(sched) != {"start", "rise", "fall"} or not all(0 <= x <= 1 for x in sched.values()) or sum(sched.values()) > 1:
        raise ValueError("Invalid KD schedule fractions")
    for key in ("cache", "student", "inference", "data", "init"):
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"Missing {key} path")
    if set(cfg["train"]) - {"epochs", "batch", "workers", "lr0", "seed", "lrf", "warmup_epochs",
                            "warmup_bias_lr", "weight_decay"}:
        raise ValueError("Unknown training settings, check the KD configuration")
    return cfg


def select_mode(cfg, mode):
    """Select a D ablation without changing any tensors required in its shared teacher cache."""
    if cfg["route"] != "D" or mode not in ("feature", "component", "joint"):
        raise ValueError("--mode feature/component/joint is only available for route D")
    disabled = {"feature": ("cls", "box"), "component": ("area", "contrast"), "joint": ()}
    for key in disabled[mode]:
        cfg["gains"][key] = 0.
    if not any(cfg["gains"].values()):
        raise ValueError(f"All losses in {mode} are disabled. Use --no-kd for a control run.")


def schedule_gain(progress, start, rise, fall):
    """Linear warm-in, plateau and fade. A zero duration disables that ramp."""
    if progress < start:
        return 0.0
    return max(0.0, min(1.0, (progress - start) / rise if rise else 1.0,
                        (1 - progress) / fall if fall else 1.0))
