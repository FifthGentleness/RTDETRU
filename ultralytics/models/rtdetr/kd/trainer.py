"""Single-device offline RT-DETR KD training with native validation and plain deployment checkpoints."""

import hashlib
import json
import random
import shutil
from copy import copy
from pathlib import Path

import numpy as np
import torch
import yaml

from ultralytics.data.utils import PIN_MEMORY
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset, RTDETRValidator
from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.utils.metrics import Metric

from .cache import Cache, _atomic_write, cache_sample, dataset_info, image_paths, sample, validate_targets, view, view_rows, views
from .config import schedule_gain, sha256
from .small_metrics import SmallObjects
from .student import build_student, pure_student


class _EpochViews(torch.utils.data.Sampler):
    """Plan the permutation and flips in the parent process, independent of worker prefetch."""

    def __init__(self, dataset):
        self.count = len(dataset)
        self.probability = dataset.cfg["flip_probability"]
        self.seed = dataset.cfg["train"]["seed"]
        self.epoch = 0

    def __len__(self):
        return self.count

    def __iter__(self):
        rng = random.Random(f"views/{self.seed}/{self.epoch}")
        indices = list(range(self.count))
        rng.shuffle(indices)
        for i in indices:
            yield i, rng.random() < self.probability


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
        if isinstance(i, tuple):
            i, flip = i
        else:
            flip = random.random() < self.cfg["flip_probability"]
        image = self.files[i]
        if self.cache:
            raw, gt, digest, _ = cache_sample(self.folder, image, len(self.names), self.cfg)
        else:
            raw, gt, digest = sample(self.folder, image, len(self.names))
        pixels, rows = view(raw, gt, self.cfg["imgsz"], flip)
        batch = {"img": pixels, "bboxes": rows[:, 1:].contiguous(), "cls": rows[:, :1].contiguous(),
                 "batch_idx": torch.zeros(len(gt)), "im_file": str(image)}
        if self.cache:
            batch["_kd_cache"] = self.cache.read(image.relative_to(self.folder), flip, digest)
        return batch

    def verify(self):
        """Check every requested view against image bytes and actual ordered training annotations."""
        for image in self.files:
            if self.cache:
                _, gt, digest, _ = cache_sample(self.folder, image, len(self.names), self.cfg)
                for flip in views(self.cfg):
                    data = self.cache.read(image.relative_to(self.folder), flip, digest)
                    try:
                        validate_targets(data, view_rows(gt, flip), self.cfg, len(self.names))
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"Invalid KD cache for {image}, flipped={flip}: {exc}") from exc
            else:
                sample(self.folder, image, len(self.names))


class _AblationValidator(RTDETRValidator):
    """Collect original-image predictions during the trainer's existing final best.pt pass."""

    def init_metrics(self, model):
        # DetectionValidator skips metrics.process when the pass has no true
        # positives. Do not inherit the previous epoch's AP or fitness.
        self.metrics.box = Metric()
        super().init_metrics(model)
        self.small = None if self.training else SmallObjects()
        self.validation_hash = hashlib.sha256()

    def preprocess(self, batch):
        if self.small is not None:
            # Hash the actual inputs before GPU transfer, including cached labels.
            for key in ("im_file", "ori_shape"):
                self.validation_hash.update(repr(batch[key]).encode())
            for key in ("img", "batch_idx", "cls", "bboxes"):
                self.validation_hash.update(batch[key].numpy().tobytes())
        return super().preprocess(batch)

    def _process_batch(self, detections, labels):
        # Native RT-DETR emits 300 predictions for every image, including background-only images.
        if self.small is not None:
            self.small.add(labels.cpu().numpy(), detections.cpu().numpy())
        return super()._process_batch(detections, labels)

    def update_metrics(self, preds, batch):
        if self.small is not None:
            # The parent calls _process_batch only when there are both GTs and predictions.
            for i, pred in enumerate(preds):
                mask = batch["batch_idx"] == i
                if not mask.any():
                    h, w = batch["ori_shape"][i]
                    boxes = pred.clone()
                    boxes[:, [0, 2]] *= w / self.args.imgsz
                    boxes[:, [1, 3]] *= h / self.args.imgsz
                    self.small.add(boxes.new_empty((0, 5)).cpu().numpy(), boxes.cpu().numpy())
                elif not len(pred):
                    from ultralytics.utils.ops import xywh2xyxy
                    h, w = batch["ori_shape"][i]
                    xyxy = xywh2xyxy(batch["bboxes"][mask]) * pred.new_tensor([w, h, w, h])
                    gt = torch.cat((batch["cls"][mask], xyxy), 1)
                    self.small.add(gt.cpu().numpy(), pred.cpu().numpy())
        super().update_metrics(preds, batch)


class KDTrainer(RTDETRTrainer):
    def train(self):
        # A break after saving the final epoch (or stripping last.pt) leaves
        # no epochs to resume. Only the final validation/export is outstanding.
        if self.resume and self.kd["route"] == "D":
            saved, checkpoint = attempt_load_one_weight(str(self.last), device="cpu", fuse=False)
            history = checkpoint.get("train_results", {}).get("epoch", [])
            # The base trainer saves last before best. Repair a break between
            # those writes, including ties (the trainer picks the latest tie).
            best = checkpoint.get("best_fitness")
            if best is not None and best == checkpoint.get("train_metrics", {}).get("fitness"):
                with self.last.open("rb") as src:
                    _atomic_write(self.best, lambda f: shutil.copyfileobj(src, f))
            del saved, checkpoint
            if history and int(history[-1]) == self.epochs:
                if not self.best.is_file():
                    raise FileNotFoundError(self.best)
                self.epoch = self.epochs - 1
                self.test_loader = self.get_dataloader(self.testset, batch_size=self.batch_size * 2,
                                                       rank=-1, mode="val")
                self.validator = self.get_validator()
                self.final_eval()
                return
        return super().train()

    def get_validator(self):
        if self.kd["route"] != "D":
            return super().get_validator()
        self.loss_names = "giou_loss", "cls_loss", "l1_loss"
        return _AblationValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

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
        # strip_optimizer removes save_dir from the checkpoint after the last
        # epoch. Recover it only from this run's matching on-disk arguments.
        if not getattr(self.args, "save_dir", None) and self.kd["route"] == "D":
            original = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
            if original.get("name") != self.args.name or self.args.name != run.name:
                raise ValueError("Checkpoint name differs from its KD run directory")
            self.args.save_dir = original.get("save_dir", "")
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

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if self.kd["route"] != "D" or mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        # A finite iterator prevents prefetch from queuing the next epoch
        # before its epoch number has been assigned. Only one device is supported.
        batch = min(batch_size, len(self.kd_views))
        workers = min(self.args.workers, batch) if batch > 1 else 0
        return torch.utils.data.DataLoader(
            self.kd_views, batch_size=batch, sampler=_EpochViews(self.kd_views),
            collate_fn=self.kd_views.collate_fn, num_workers=workers, persistent_workers=workers > 0,
            generator=torch.Generator().manual_seed(self.args.seed), pin_memory=PIN_MEMORY)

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
        if trainer.kd["route"] == "D":
            trainer.train_loader.sampler.epoch = trainer.epoch
            # Recreate the same noise/dropout stream on a resumed epoch.
            rng = random.Random(f"model/{trainer.args.seed}/{trainer.epoch}")
            random.seed(rng.getrandbits(64))
            np.random.seed(rng.getrandbits(32))
            torch.manual_seed(rng.getrandbits(63))

    @staticmethod
    def _log_batch(trainer):
        for key, value in trainer.model.kd_log.items():
            trainer.kd_sums[key] = trainer.kd_sums.get(key, 0) + value

    def save_metrics(self, metrics):
        if self.kd["route"] == "D":
            metrics["selection/fitness"] = float(self.fitness)
        for key, value in self.kd_sums.items():
            metrics[f"kd/{key}"] = value.item() / self.step_in_epoch
        super().save_metrics(metrics)

    def final_eval(self):
        super().final_eval()
        best_epoch = None
        # The regular best/last remain training artifacts; export EMA through a fresh, unwrapped detector.
        for path in (self.best, self.last):
            if path.is_file():
                source, ckpt = attempt_load_one_weight(str(path), device="cpu", fuse=False)
                if path == self.best and ckpt.get("train_results", {}).get("epoch"):
                    best_epoch = int(ckpt["train_results"]["epoch"][-1])
                clean = pure_student(source)
                torch.save({"model": clean, "ema": None, "epoch": -1, "train_args": ckpt["train_args"],
                            "train_metrics": ckpt.get("train_metrics", {})},
                           path.with_name(path.stem + "-student.pt"))
        if self.kd["route"] == "D" and best_epoch is not None and self.validator.small is not None:
            box = self.validator.metrics.box
            result = dict(best_epoch=best_epoch, epochs=self.epoch + 1, images=int(self.validator.seen),
                          validation_sha256=self.validator.validation_hash.hexdigest(),
                          val_batch=self.validator.dataloader.batch_size,
                          student_sha256=sha256(self.best.with_name("best-student.pt")),
                          instances=int(self.validator.nt_per_class.sum()), precision=float(box.mp),
                          recall=float(box.mr), ap50=float(box.map50), ap75=float(box.map75),
                          ap50_95=float(box.map), inference_ms=float(self.validator.speed["inference"]),
                          **self.validator.small.result())
            payload = json.dumps(result, indent=2, allow_nan=False).encode()
            _atomic_write(self.save_dir / "kd_result.json", lambda f: f.write(payload))
