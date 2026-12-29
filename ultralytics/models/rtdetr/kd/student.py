"""Training-only FSV7 wrapper. Keep detection, DN and inference on the original model path."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import torch

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel, attempt_load_one_weight

from .alignment import align
from .neighbor import PhaseReadout, neighbor_loss
from .shared_query import capture_projected, shared_query_loss
from .spatial import spatial_loss


def _tap(features, key):
    def record(_module, _inputs, output):
        features[key] = output
    return record


class KDStudent(RTDETRDetectionModel):
    """Distill only when computing a training loss, never in eval/export or prediction."""

    def configure(self, cfg):
        self.kd = deepcopy(cfg)
        self.kd_log = {}
        if len(self.model) != 25 or type(self.model[17]).__name__ != "CCFFP2V7" or self.yaml.get("loss_name"):
            raise ValueError("Use the FSV7 training YAML with its original detection criterion.")
        head = self.model[-1]
        if type(head) is not RTDETRDecoder or head.num_queries != 300 or len(head.dec_score_head) != 3:
            raise ValueError("Use the original 300-query, 3-layer RTDETRDecoder for training. Fusion is eval-only.")
        if cfg["route"] == "A" and cfg["gains"]["phase"]:
            # A control and a KD run should see the same subsequent sampling RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.kd_phase = PhaseReadout()
        return self

    def loss(self, batch, preds=None):
        if not self.training or not any(self.kd["gains"].values()):
            return super().loss(batch, preds)
        if preds is not None:
            raise ValueError("KD training must capture the original student forward")
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()

        route = self.kd["route"]
        taps, matches = {}, {}

        def capture_ordinary(_module, args):
            # RTDETRDetectionModel.loss has already removed DN and prepended encoder predictions.
            (boxes, logits), targets = args[:2]
            taps.update(boxes=boxes, logits=logits, targets=targets)
            if boxes.shape[0] != 4:
                raise ValueError("Expected [Encoder, D1, D2, D3] for this student")

        def capture_match(_module, args, result):
            # The native matcher receives views of the exact criterion stack, in non-layer order.
            if args[2] is taps["targets"]["bboxes"]:
                for layer in (-1, -2):
                    if args[0].data_ptr() == taps["boxes"][layer].data_ptr():
                        matches[layer] = result

        with ExitStack() as hooks:
            hooks.enter_context(self.criterion.register_forward_pre_hook(capture_ordinary))
            if route == "C":
                taps["levels"] = hooks.enter_context(capture_projected(self.model[-1]))
            else:
                hooks.enter_context(self.criterion.matcher.register_forward_hook(capture_match))
                weights = self.kd["gains"]
                if route == "B" or (route == "D" and (weights["area"] or weights["contrast"])):
                    hooks.enter_context(self.model[2].register_forward_hook(_tap(taps, "p2")))
                if route == "B" or weights.get("phase") or weights.get("contrast"):
                    hooks.enter_context(self.model[17].register_forward_hook(_tap(taps, "f3")))
            detection, items = super().loss(batch)
        # All hooks are removed before the separate C decoder pass or checkpoint serialization.
        if route != "C" and set(matches) != {-1, -2}:
            raise RuntimeError("Missing native D2/D3 assignments. Check the student loss configuration.")
        if (route == "D" and self.kd["gains"]["box"] and torch.is_grad_enabled()
                and taps["boxes"].requires_grad and detection.requires_grad):
            # Stop at the criterion inputs. This captures L1 + GIoU exactly,
            # without a second backward through the network or populating .grad.
            grad, = torch.autograd.grad(detection, taps["boxes"], retain_graph=True, allow_unused=True)
            if grad is not None:
                taps["native_box_grad"] = grad[-1].detach()
        extra = self._distill(taps, matches, batch["_kd_cache"], batch["_kd_gain"])
        return detection + extra, items

    def _distill(self, taps, matches, records, gain):
        route, params, gains = (self.kd[k] for k in ("route", "params", "gains"))
        targets = taps["targets"]
        device = targets["bboxes"].device
        if len(records) != len(targets["gt_groups"]):
            raise ValueError("Missing teacher view in this batch")
        phase = self.kd_phase(taps["f3"]) if hasattr(self, "kd_phase") else None
        totals, active, counts, diagnostics = {}, {}, {}, {}
        offset = 0
        for i, n in enumerate(targets["gt_groups"]):
            gt = targets["bboxes"][offset:offset + n]
            labels = targets["cls"][offset:offset + n]
            cache = {key: value.detach().to(device, non_blocking=True) for key, value in records[i].items()}
            stats = {}
            if route == "C":
                losses = shared_query_loss(self.model[-1], taps["levels"], gt, labels, cache,
                                           image_index=i, stats=stats, **params)
            else:
                def matched(layer):
                    return align(taps["boxes"][layer, i], taps["logits"][layer, i], matches[layer][i], n, offset)

                if route == "A":
                    d2 = matched(-2) if gains["cls"] else None
                    losses = neighbor_loss(None if phase is None else phase[i], gt, labels, matched(-1),
                                           cache, cache, d2=d2, imgsz=self.kd["imgsz"], stats=stats, **params)
                elif route == "D":
                    losses = {}
                    if gains["area"]:
                        from .area import area_loss
                        losses["loss_kd_area"] = area_loss(
                            taps["p2"][i], gt, cache["area_p2"], ignore_boxes=cache["ignore_boxes"],
                            context_weight=params["context_weight"], stats=stats)
                    if gains["contrast"]:
                        from .contrast import contrast_loss
                        features = {key: taps[key][i] for key in ("p2", "f3")}
                        losses["loss_kd_contrast"] = contrast_loss(
                            features, gt, cache, imgsz=self.kd["imgsz"], ignore_boxes=cache["ignore_boxes"],
                            stats=stats)
                    if gains["cls"] or gains["box"]:
                        from .component import component_loss
                        d3 = matched(-1)
                        box_grad = None
                        if "native_box_grad" in taps:
                            box_grad = taps["native_box_grad"][i, d3["query_id"].clamp_min(0)]
                        losses.update(component_loss(
                            gt, labels, d3, cache, d2_logits=taps["logits"][-2, i], native_box_grad=box_grad,
                            d2_query_id=matched(-2)["query_id"], imgsz=self.kd["imgsz"],
                            fusion_alpha=params["fusion_alpha"], shift_px=params["shift_px"],
                            stats=stats, reduction="sum"))
                    for name in ("paired", "valid_directions"):
                        if name in stats:
                            diagnostics[name + "_count"] = diagnostics.get(name + "_count", 0) + stats[name]
                else:
                    features = {k: taps[k][i] for k in ("p2", "f3")}
                    losses = spatial_loss(features, gt, labels, matched(-1), cache, cache, stats=stats, **params)
            offset += n
            for key, value in losses.items():
                totals[key] = totals.get(key, 0) + value
                if route == "D" and key in ("loss_kd_cls", "loss_kd_box"):
                    # Same per-pair scale for sparse and crowded frames.
                    denominator = stats["paired"]
                elif route == "D" and key == "loss_kd_contrast":
                    denominator = (stats["valid_directions"] > 0).long()
                else:
                    denominator = (stats[key] > 0).long()
                active[key] = active.get(key, 0) + denominator
                counts[key] = counts.get(key, 0) + stats[key]

        self.kd_log = {k: value.detach().float() for k, value in diagnostics.items()}
        extra = taps["logits"].new_zeros(())
        for name, weight in gains.items():
            key = "loss_kd_" + name
            if route == "D" and not weight:
                continue
            loss = totals[key] / active[key].clamp_min(1)
            weighted = gain * weight * loss
            extra = extra + weighted
            self.kd_log[name] = loss.detach()
            self.kd_log[name + "_weighted"] = weighted.detach()
            self.kd_log[name + "_count"] = counts[key].detach().float()
        if not torch.isfinite(extra):
            raise FloatingPointError("Non-finite KD objective")
        return extra


def build_student(cfg, names, scratch=False):
    student = KDStudent(cfg["student"], nc=len(names), verbose=False)
    if not scratch:
        if not Path(cfg["init"]).is_file():
            raise FileNotFoundError(cfg["init"])
        source, _ = attempt_load_one_weight(cfg["init"], device="cpu", fuse=False)
        if [source.names[i] for i in range(len(source.names))] != list(names):
            raise ValueError("Student checkpoint has a different class order")
        student.load_state_dict(source.state_dict(), strict=True)
    student.names = dict(enumerate(names))
    return student.configure(cfg)


def pure_student(student):
    """Rebuild only the inference backbone, neck and decoder; no wrapping class, KD state or adapter."""
    clean = RTDETRDetectionModel(deepcopy(student.yaml), nc=len(student.names), verbose=False)
    clean.model.load_state_dict(student.model.state_dict(), strict=True)
    clean.names = deepcopy(student.names)
    clean.nc = len(clean.names)
    return clean.eval()
