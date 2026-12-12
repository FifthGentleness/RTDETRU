"""Single-device offline RT-DETR KD training with native validation and plain deployment checkpoints."""

import random
from pathlib import Path

import torch
import yaml

from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.nn.tasks import attempt_load_one_weight

from .cache import Cache, dataset_info, image_paths, sample, validate_targets, view, view_rows, views
from .config import schedule_gain
from .student import build_student, pure_student


class KDViews(torch.utils.data.Dataset):
    """Identical stretch/flip preprocessing for KD and no-KD controls."""

    collate_fn = staticmethod(RTDETRDataset.collate_fn)

    def __init__(self, cfg):
        self.cfg = cfg
        self.folder, self.names = dataset_info(cfg)
        self.files = image_paths(self.folder)
        self.cache = Cache(cfg, self.names) if any(cfg["gains"].values()) else None
        if self.cache:
            for image in self.files:
                for flip in views(cfg):
                    target = self.cache.path(image.relative_to(self.folder), flip)
                    if not target.is_file():
                        raise FileNotFoundError(f"Missing {target}. Finish tools/kd/cache_teacher.py first.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image = self.files[i]
        raw, gt, digest = sample(self.folder, image, len(self.names))
        flip = random.random() < self.cfg["flip_probability"]
        pixels, rows = view(raw, gt, self.cfg["imgsz"], flip)
        batch = {"img": pixels, "bboxes": rows[:, 1:].contiguous(), "cls": rows[:, :1].contiguous(),
                 "batch_idx": torch.zeros(len(gt)), "im_file": str(image)}
        if self.cache:
            batch["_kd_cache"] = self.cache.read(image.relative_to(self.folder), flip, digest)
        return batch

    def verify(self):
        """Check every requested view against image bytes and actual ordered training annotations."""
        for image in self.files:
            _, gt, digest = sample(self.folder, image, len(self.names))
            if self.cache:
                for flip in views(self.cfg):
                    data = self.cache.read(image.relative_to(self.folder), flip, digest)
                    try:
                        validate_targets(data, view_rows(gt, flip), self.cfg, len(self.names))
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"Invalid KD cache for {image}, flipped={flip}: {exc}") from exc


class KDTrainer(RTDETRTrainer):
    def __init__(self, kd, dataset, scratch=False, **kwargs):
        self.kd, self.kd_views, self.scratch = kd, dataset, scratch
        self.kd_settings = dict(kd, scratch=scratch, cache_id=dataset.cache.signature if dataset.cache else None)
        self.kd_sums = {}
        self.step_in_epoch = 0
        super().__init__(**kwargs)
        if Path(self.trainset).resolve() != dataset.folder or list(self.data["names"].values()) != dataset.names:
            raise ValueError("Trainer and teacher cache disagree on training directory or class order")
        if not self.resume:
            snapshot = self.save_dir / "kd.yaml"
            snapshot.write_text(yaml.safe_dump(self.kd_settings, sort_keys=False), encoding="utf-8")
        self.add_callback("on_train_epoch_start", self._reset_kd_log)
        self.add_callback("on_train_batch_end", self._log_batch)

    def check_resume(self, overrides):
        # The base trainer writes args.yaml immediately after this hook. Reject unrelated runs first.
        if not self.args.resume:
            return super().check_resume(overrides)
        last = Path(self.args.resume).resolve()
        run = last.parent.parent
        snapshot = run / "kd.yaml"
        if (not last.is_file() or last != run / "weights" / "last.pt" or not snapshot.is_file()
                or yaml.safe_load(snapshot.read_text(encoding="utf-8")) != self.kd_settings):
            raise ValueError("Resume requires the same KD configuration, teacher cache and unfinished weights/last.pt")
        super().check_resume(overrides)
        if Path(getattr(self.args, "save_dir", "")).resolve() != run:
            raise ValueError("Checkpoint save_dir differs from its KD run directory")

    def setup_model(self):
        # Keep deployment initialization strict. Only training checkpoints can restore the extra readout.
        self.model = build_student(self.kd, self.kd_views.names, self.scratch or self.resume)
        if self.resume:
            _, checkpoint = attempt_load_one_weight(self.args.model, device="cpu", fuse=False)
            if checkpoint.get("optimizer") is None or checkpoint.get("epoch", -1) < 0:
                raise ValueError("Use an unfinished KD checkpoint with optimizer state to resume")
            self.model.load_state_dict(checkpoint["model"].float().state_dict(), strict=True)
            return checkpoint

    def build_dataset(self, img_path, mode="val", batch=None):
        if mode == "train":
            return self.kd_views
        return super().build_dataset(img_path, mode, batch)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        steps = len(self.train_loader)
        progress = (self.epoch * steps + self.step_in_epoch + .5) / (self.epochs * steps)
        batch["_kd_gain"] = schedule_gain(progress, **self.kd["schedule"])
        self.step_in_epoch += 1
        return batch

    @staticmethod
    def _reset_kd_log(trainer):
        trainer.kd_sums.clear()
        trainer.step_in_epoch = 0

    @staticmethod
    def _log_batch(trainer):
        for key, value in trainer.model.kd_log.items():
            trainer.kd_sums[key] = trainer.kd_sums.get(key, 0) + value

    def save_metrics(self, metrics):
        for key, value in self.kd_sums.items():
            metrics[f"kd/{key}"] = value.item() / self.step_in_epoch
        super().save_metrics(metrics)

    def final_eval(self):
        super().final_eval()
        # The regular best/last remain training artifacts; export EMA through a fresh, unwrapped detector.
        for path in (self.best, self.last):
            if path.is_file():
                source, ckpt = attempt_load_one_weight(str(path), device="cpu", fuse=False)
                clean = pure_student(source)
                torch.save({"model": clean, "ema": None, "epoch": -1, "train_args": ckpt["train_args"],
                            "train_metrics": ckpt.get("train_metrics", {})},
                           path.with_name(path.stem + "-student.pt"))
