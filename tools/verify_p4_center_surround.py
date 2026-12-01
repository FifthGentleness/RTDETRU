"""Run from the repo root with python -m tools.verify_p4_center_surround."""

from pathlib import Path

import torch
import yaml

from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.extra_modules import AIFI_P4CenterSurround
from ultralytics.nn.modules.transformer import AIFI
from ultralytics.utils.torch_utils import get_flops


CFG_DIR = Path("ultralytics/cfg/models/rt-detr")
BASE = "rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7"


@torch.no_grad()
def check_local_read():
    # With zero query logits and identity V/output, each read is an arithmetic mean.
    layer = AIFI_P4CenterSurround((4, 4), cm=16, num_heads=1, read_width=4, read_heads=1).eval()
    layer.read_kv.weight[4:].copy_(torch.eye(4).reshape(4, 4, 1, 1))
    layer.read_out.weight.copy_(torch.eye(4))
    for h, w in ((3, 5), (1, 1)):
        p4 = torch.randn(2, 4, 2 * h, 2 * w)
        tokens = torch.zeros(2, h * w, 4)
        expected = torch.zeros_like(tokens)
        for y in range(h):
            for x in range(w):
                center = p4[:, :, 2*y:2*y+2, 2*x:2*x+2].mean(dim=(-1, -2))
                ring = [p4[:, :, i, j] for i in range(max(0, 2*y-1), min(2*h, 2*y+3))
                        for j in range(max(0, 2*x-1), min(2*w, 2*x+3))
                        if i not in (2*y, 2*y+1) or j not in (2*x, 2*x+1)]
                if ring:
                    expected[:, y*w+x] = center - torch.stack(ring).mean(0)
        torch.testing.assert_close(layer._read_contrast(tokens, p4), expected)

    native = AIFI(4, 16, 1).eval()
    layer.load_state_dict(native.state_dict(), strict=False)
    p5 = torch.randn(2, 4, 3, 5)
    const = torch.randn(2, 4, 1, 1).expand(-1, -1, 6, 10)
    layer.offset_bias.normal_()
    torch.testing.assert_close(layer((const, p5)), native(p5))
    p4 = torch.randn_like(const)
    assert not torch.allclose(layer((p4, p5)), native(p5))
    layer.read_out.weight.zero_()
    torch.testing.assert_close(layer((p4, p5)), native(p5), rtol=0, atol=0)
    print("Local reference, image borders, isolated cell, constant P4 and native AIFI parity passed.")


def check_detector(cfg):
    torch.manual_seed(17)
    wrapper = RTDETR(str(cfg))
    assert wrapper.task_map["detect"]["trainer"] is RTDETRTrainer
    model = wrapper.model.cpu().eval()
    x = torch.rand((1, 3, 640, 640), generator=torch.Generator().manual_seed(177))
    thop_gflops = get_flops(model, 640)
    with torch.no_grad(), torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
    ) as profile:
        predictions = model(x)[0]
    assert predictions.shape == (1, 300, 14) and torch.isfinite(predictions).all()
    counted = {op.key: op.flops for op in profile.key_averages() if op.flops}
    print("L10 / model parameters", *(sum(p.numel() for p in m.parameters()) for m in (model.model[10], model)))
    print("THOP / profiler GFLOPs", thop_gflops, sum(counted.values()) / 1e9, sorted(counted))
    del profile

    model.train()
    batch = {"img": x, "batch_idx": torch.tensor([0, 0]), "cls": torch.tensor([[1], [3]]),
             "bboxes": torch.tensor([[0.35, 0.38, 0.04, 0.06], [0.70, 0.65, 0.12, 0.09]])}
    torch.manual_seed(211)
    loss, components = model.loss(batch)
    assert torch.isfinite(loss) and torch.isfinite(components).all()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    layer = model.model[10]
    if isinstance(layer, AIFI_P4CenterSurround):
        for param in (layer.read_query.weight, layer.read_kv.weight, layer.read_out.weight,
                      layer.gain_logit, layer.offset_bias):
            assert torch.count_nonzero(param.grad)
    print(type(model.criterion).__name__, type(model.criterion.matcher).__name__, "loss", loss.item(),
          "finite gradient tensors", len(gradients))


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(17)
    base = CFG_DIR / (BASE + ".yaml")
    variant = CFG_DIR / (BASE + "-AIFI-P4CenterSurround.yaml")
    with base.open(encoding="utf-8") as f, variant.open(encoding="utf-8") as g:
        original, modified = yaml.safe_load(f), yaml.safe_load(g)
    assert modified["head"][1] == [[6, 9], 1, "AIFI_P4CenterSurround", [1024, 8, 64, 4]]
    modified["head"][1] = original["head"][1]
    assert original == modified
    check_local_read()
    for config in (base, variant):
        check_detector(config)
