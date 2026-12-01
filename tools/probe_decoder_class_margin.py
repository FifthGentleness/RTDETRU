"""Compare two short VisDrone training forks from the same V7 best checkpoint."""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import RTDETR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('baseline', 'margin'))
    parser.add_argument('output', type=Path, help='New experiment directory for this fork')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset = ROOT / 'dataset' / 'visdrone'
    # Copy the subset so that scanning it cannot replace the full training-label cache.
    images = output / 'subset/images/train'
    labels = output / 'subset/labels/train'
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    samples = random.Random(0).sample(sorted((dataset / 'images/train').glob('*.jpg')), 48)
    for image in samples:
        shutil.copyfile(image, images / image.name)
        label = dataset / 'labels/train' / image.with_suffix('.txt').name
        if label.exists():
            shutil.copyfile(label, labels / label.name)
    data = yaml.safe_load((ROOT / 'dataset/data.yaml').read_text(encoding='utf-8'))
    data.update(path=str(output), train=str(images), val=str(dataset / 'images/val'))
    data_yaml = output / 'data.yaml'
    data_yaml.write_text(yaml.safe_dump(data), encoding='utf-8')

    stem = 'rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7'
    suffix = '-DecoderClassMargin' if args.variant == 'margin' else ''
    model = RTDETR(str(ROOT / 'ultralytics/cfg/models/rt-detr' / (stem + suffix + '.yaml')))
    model.load(str(ROOT / 'runs/train' / stem / 'weights/best.pt'))
    metrics = model.train(data=str(data_yaml), imgsz=640, batch=1, epochs=1, workers=0, device='0',
                          seed=0, deterministic=True, optimizer='AdamW', lr0=1e-4, weight_decay=1e-4,
                          warmup_epochs=0, amp=False, plots=False, project=str(output), name='train')
    box = metrics.box
    summary = dict(criterion=type(model.trainer.model.criterion).__name__, steps=len(samples),
                   map50_95=box.map, map50=box.map50, map75=box.map75, per_class=box.maps.tolist())
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
