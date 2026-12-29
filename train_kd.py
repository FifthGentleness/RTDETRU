"""Train A/B/C/D or an equal-budget, identical-view FSV7 control using offline targets."""

import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to a training YAML under ultralytics/cfg/kd/")
    parser.add_argument("--device", default="0", help="One GPU index or cpu")
    parser.add_argument("--name", help="Run name under runs/train")
    parser.add_argument("--cache", help="Override the teacher cache directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-kd", action="store_true", help="Equal-budget control using the same image views")
    modes.add_argument("--mode", choices=("feature", "component", "joint"),
                       help="Route D only. Select one innovation or train both (default: YAML gains).")
    parser.add_argument("--scratch", action="store_true", help="Random initialization, use the YAML's training schedule")
    parser.add_argument("--check", action="store_true", help="Verify the student and all required caches, then exit")
    parser.add_argument("--resume", type=Path, help="Unfinished matching KD last.pt. Use the same CLI settings.")
    for key in ("epochs", "workers", "seed", "batch"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--lr0", type=float)
    args = parser.parse_args()
    if args.resume and (args.check or not args.resume.is_file()):
        parser.error("--resume requires an existing checkpoint and cannot be combined with --check")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("Use one GPU index, e.g. --device 0, or --device cpu")
    return args


def main():
    args = parse_args()
    from ultralytics.models.rtdetr.kd.config import load_config, select_mode
    from ultralytics.models.rtdetr.kd.student import build_student
    from ultralytics.models.rtdetr.kd.trainer import KDTrainer, KDViews

    cfg = load_config(args.config)
    if args.mode:
        select_mode(cfg, args.mode)
    if args.cache:
        cfg["cache"] = args.cache
    if args.no_kd:
        cfg["gains"] = dict.fromkeys(cfg["gains"], 0.)
    train = cfg["train"]
    for key in ("epochs", "workers", "seed", "batch", "lr0"):
        value = getattr(args, key)
        if value is not None:
            train[key] = value
    if min(train["epochs"], train["batch"]) < 1 or train["workers"] < 0 or not train["lr0"] > 0:
        raise ValueError("Invalid epochs, batch, workers or lr0")
    dataset = KDViews(cfg)
    if args.check:
        student = build_student(cfg, dataset.names, args.scratch)
        dataset.verify()
        print(f"OK: route={cfg['route']}, images={len(dataset)}, KD={bool(dataset.cache)}, "
              f"classes={len(student.names)}, no training started.")
        return
    suffix = "-control" if args.no_kd else ("-" + args.mode if args.mode else "")
    name = args.name or ("kd-" + cfg["route"].lower() + suffix)
    overrides = dict(model=cfg["student"], data=cfg["data"], imgsz=cfg["imgsz"], device=args.device,
                     project="runs/train", name=name, task="detect", mode="train", pretrained=False,
                     optimizer="AdamW", cos_lr=True, amp=False, plots=False, patience=0, close_mosaic=0,
                     mosaic=0., mixup=0., copy_paste=0., fliplr=cfg["flip_probability"], flipud=0.,
                     scale=0., translate=0., hsv_h=0., hsv_s=0., hsv_v=0., cache=False,
                     resume=str(args.resume) if args.resume else False, **train)
    trainer = KDTrainer(cfg, dataset, args.scratch, overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
