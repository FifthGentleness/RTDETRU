"""Evaluate an exported, pure RT-DETR student at the four fixed VisDrone inference settings."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = (("E00", 300, 0.0), ("E01", 300, 0.6), ("E10", 780, 0.0), ("E11", 780, 0.6))


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Trusted local student .pt, without KD modules")
    parser.add_argument("--config", required=True, type=Path, help="Route YAML with inference, data and imgsz")
    parser.add_argument("--device", default="0", help="CUDA device or cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path, help="New JSON file for all four evaluations")
    args = parser.parse_args()
    if args.weights.suffix.lower() != ".pt" or not args.weights.is_file():
        parser.error("--weights must point to a local .pt student checkpoint")
    if not args.config.is_file():
        parser.error("--config must point to an existing KD YAML")
    if args.batch < 1 or args.workers < 0:
        parser.error("batch must be positive and workers non-negative")
    if args.output.suffix.lower() != ".json" or args.output.exists():
        parser.error("--output must be a new .json file")
    return args


def _evaluate(checkpoint, inference, data, imgsz, args, queries, d2):
    from ultralytics import RTDETR
    from ultralytics.models.rtdetr.val import RTDETRValidator
    from ultralytics.nn.extra_modules.decoder_class_fusion import RTDETRDecoderClassFusion

    # The validator may fuse BN into this instance. Start every case from the same unfused checkpoint.
    model = RTDETR(str(inference))
    model.model.load_state_dict(checkpoint.model.state_dict(), strict=True)
    model.model.names = checkpoint.model.names
    head = model.model.model[-1]
    if (not isinstance(head, RTDETRDecoderClassFusion) or head.learnt_init_query or
            head.num_queries != 300 or head.decoder.eval_idx != 2):
        raise ValueError("Expected the 3-layer configurable DecoderClassFusion student with 300 native queries.")
    head.inference_queries = queries
    head.output_topk = 300
    head.d2_weight, head.d3_weight = d2, 1.0 - d2

    def check_budget(module, inputs, output):
        # This head can silently clamp K when there are too few encoder tokens.
        if output[0].shape[1] != 300 or output[1][0].shape[2] != queries:
            raise RuntimeError(f"Expected {queries} decoder queries and 300 predictions. Check imgsz.")

    settings = dict(model.overrides, mode="val", rect=True, data=str(data), split="val", imgsz=imgsz,
                    device=args.device, batch=args.batch, workers=args.workers, half=False, augment=False,
                    plots=False, verbose=False, save_json=False, save_txt=False)
    validator = RTDETRValidator(args=settings, save_dir=args.output.parent, _callbacks=model.callbacks)
    with head.register_forward_hook(check_budget):
        validator(model=model.model)
    metrics = validator.metrics.box
    return dict(inference_queries=queries, output_topk=300, d2_weight=d2, d3_weight=1.0 - d2,
                images=int(validator.seen), instances=int(validator.nt_per_class.sum()),
                precision=float(metrics.mp), recall=float(metrics.mr),
                ap50=float(metrics.map50), ap75=float(metrics.map75), ap50_95=float(metrics.map),
                inference_ms_per_image=float(validator.speed["inference"]))


def main():
    args = _arguments()
    sys.path.insert(0, str(ROOT))
    import torch
    import yaml
    from ultralytics import RTDETR
    from ultralytics.models.rtdetr.kd.config import load_config, sha256

    cfg = load_config(args.config)
    inference = (ROOT / cfg["inference"]).resolve(strict=True)
    data = (ROOT / cfg["data"]).resolve(strict=True)
    checkpoint = RTDETR(str(args.weights.resolve()))

    def ordered(names):
        return [names[i] for i in range(len(names))]

    names = yaml.safe_load(data.read_text(encoding="utf-8"))["names"]
    if ordered(names) != ordered(checkpoint.model.names):
        raise ValueError("Checkpoint and validation data use different class orders.")

    protocol = dict(route=cfg["route"], checkpoint=str(args.weights.resolve()), checkpoint_sha256=sha256(args.weights),
                    inference=str(inference), inference_sha256=sha256(inference), config_sha256=sha256(args.config),
                    data=str(data), data_sha256=sha256(data), split="val", imgsz=cfg["imgsz"], batch=args.batch,
                    device=args.device, torch=str(torch.__version__), half=False, metrics_unit="fraction")
    cases = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case, queries, d2 in CASES:
        print(f"{case}: queries={queries}, D2={d2:g}, D3={1 - d2:g}", flush=True)
        row = _evaluate(checkpoint, inference, data, cfg["imgsz"], args, queries, d2)
        if not row["instances"] or (cases and any(row[k] != cases["E00"][k] for k in ("images", "instances"))):
            raise RuntimeError("Validation set has no GT or sample counts differ between cases.")
        cases[case] = row
        print(f"{case}: AP50 {row['ap50']:.3%}, AP75 {row['ap75']:.3%}, AP {row['ap50_95']:.3%}", flush=True)

    differences = {}
    for first, last in (("E00", "E01"), ("E00", "E10"), ("E10", "E11"), ("E00", "E11")):
        differences[f"{last}-{first}"] = {
            key: 100 * (cases[last][key] - cases[first][key]) for key in ("ap50", "ap75", "ap50_95")}
    report = dict(protocol=protocol, cases=cases, delta_pp=differences)
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(serialized + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
