"""Compare V7 inference and synchronized CUDA training steps on a fixed VisDrone minibatch."""

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ultralytics import RTDETR

BASE = 'rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7'
CONFIGS = ROOT / 'ultralytics/cfg/models/rt-detr'


def train_batch(size, count):
    source = ROOT / 'dataset/visdrone'
    files = sorted((source / 'images/train').glob('*.jpg'))[:count]
    if len(files) != count:
        raise ValueError(f'Expected {count} training images, found {len(files)}')
    images, labels, indices = [], [], []
    for i, path in enumerate(files):
        rgb = cv2.resize(cv2.imread(str(path)), (size, size))[:, :, ::-1]
        images.append(rgb.transpose(2, 0, 1))
        label_path = source / 'labels/train' / f'{path.stem}.txt'
        rows = np.loadtxt(str(label_path), dtype=np.float32).reshape(-1, 5)
        labels.append(torch.from_numpy(rows))
        indices.append(torch.full((len(rows),), i, dtype=torch.long))
    print('Images / GT', [(p.name, len(rows)) for p, rows in zip(files, labels)])
    labels = torch.cat(labels).cuda()
    return dict(img=torch.from_numpy(np.stack(images)).cuda().float().div_(255),
                cls=labels[:, :1], bboxes=labels[:, 1:], batch_idx=torch.cat(indices).cuda())


def measure(config, weights, batch, steps):
    torch.manual_seed(107)
    model = RTDETR(str(config)).load(str(weights)).model.cuda()
    model.eval()
    with torch.no_grad():
        prediction = model(batch['img'])[0].cpu()
    model.train()
    model.criterion = model.init_criterion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    times, peaks = [], []
    for i in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss, _ = model.loss(batch)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite total loss on step {i}')
        if i:
            times.append(elapsed * 1000)
            peaks.append(torch.cuda.max_memory_allocated() / 2**20)
    print(f'{config.stem}: median {statistics.median(times):.2f} ms, peak allocated {max(peaks):.2f} MiB')

    # Inspect the extra gradient outside timed steps.
    if hasattr(model.criterion, 'margin_gain'):
        extra = []
        hook = model.criterion.register_forward_hook(lambda _, args, losses: extra.append(losses['loss_class_margin']))
        try:
            model.loss(batch)
        finally:
            hook.remove()
        grad, = torch.autograd.grad(extra[0], model.model[-1].dec_score_head[-1].weight)
        print(f'Margin {extra[0].item():.8f}, D3 score-head gradient norm {grad.norm().item():.8f}')
    return prediction


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/train' / BASE / 'weights/best.pt')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--steps', type=int, default=6, help='Measured steps following one warmup update')
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.steps) < 1:
        parser.error('--imgsz, --batch and --steps must be positive')
    torch.set_num_threads(2)
    batch = train_batch(args.imgsz, args.batch)
    native = measure(CONFIGS / f'{BASE}.yaml', args.weights, batch, args.steps)
    gc.collect()
    torch.cuda.empty_cache()
    variant = measure(CONFIGS / f'{BASE}-DecoderClassMargin.yaml', args.weights, batch, args.steps)
    torch.testing.assert_close(native, variant, rtol=0, atol=0)
    print(f'Identical pre-update inference output {tuple(native.shape)}')
