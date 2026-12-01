"""Check the V7 decoder class margin against hand-computed training examples.

Run from the repository root with python -m tools.check_decoder_class_margin.
"""

from pathlib import Path

import torch
import yaml

from ultralytics import RTDETR
from ultralytics.utils.loss_plugins import build_loss


MODEL_DIR = Path(__file__).resolve().parents[1] / 'ultralytics/cfg/models/rt-detr'
BASE = 'rtdetr-r18-DSAWACGAv5-P2SPDOKMFSV7'
EXTRA = 'loss_class_margin'


def fixture(dtype, device='cpu'):
    # Encoder, D1, D2 and D3. Each nonempty image has three GTs in slots 2, 0, 1.
    boxes = torch.tensor([.98, .98, .0625, .0625], device=device).repeat(4, 3, 5, 1)
    scores = torch.full((4, 3, 5, 10), -5., dtype=dtype, device=device)
    targets = []
    for target in range(6):
        image = 0 if target < 3 else 2
        col = target % 3
        slot = (2, 0, 1)[col]
        width = 1 / 512 if target == 2 else .125
        box = torch.tensor([(.125, .5, .8125)[col], (.25, .5, .75)[image], width, width], device=device)
        targets.append(box)
        boxes[:, image, slot] = box
        scores[:, image, slot, target] = 2.
        # D2 and D3 have different strongest competing classes.
        scores[-2, image, slot, 6] = 0.
        scores[-1, image, slot, 7] = 0.

    scores[-2, 0, 2, 0] = 4.  # cap at 2, D3 margin -0.5, linear Huber
    scores[-1, 0, 2, 0] = -.5
    boxes[-1, 0, 2, 2] *= .5
    # D2 assigns GT 0 to a different slot. The extra term must still use D3's assignment.
    boxes[-2, 0, 4] = boxes[-2, 0, 2]
    scores[-2, 0, 4, 0] = 7.
    scores[-2, 0, 0, 1] = 1.  # D3 margin +0.5, quadratic Huber
    scores[-1, 0, 0, 1] = .5
    scores[-1, 0, 1, 2] = 4.  # tiny box, D3 already better
    scores[-2, 2, 2, 3] = -.5  # incorrect teacher
    scores[-1, 2, 2, 3] = -1.
    boxes[-2, 2, 0, 2] *= .25  # insufficient teacher overlap
    scores[-1, 2, 0, 4] = 0.
    boxes[-1, 2, 1, 0] += .14  # zero student overlap
    scores[-1, 2, 1, 5] = .5
    batch = {'cls': torch.arange(6, device=device), 'bboxes': torch.stack(targets), 'gt_groups': [3, 0, 3]}
    # Two positive DN groups plus noise slots per image, for D1 through D3 only.
    dn_boxes = boxes[1:, :, :3].repeat(1, 1, 3, 1).requires_grad_()
    dn_scores = scores[1:, :, :3].repeat(1, 1, 3, 1).requires_grad_()
    pos = torch.tensor([2, 0, 1, 5, 3, 4])
    dn_meta = {'dn_pos_idx': [pos, torch.empty(0, dtype=torch.long), pos], 'dn_num_group': 2}
    return (boxes.requires_grad_(), scores.requires_grad_()), batch, (dn_boxes, dn_scores, dn_meta)


def run_recorded(criterion, preds, batch, dn):
    calls = []

    def record(_module, args, assignments):
        layer = next(i for i, box in enumerate(preds[0]) if args[0].data_ptr() == box.data_ptr())
        calls.append((layer, [(src.tolist(), dst.tolist()) for src, dst in assignments]))

    handle = criterion.matcher.register_forward_hook(record)
    try:
        return criterion(preds, batch, *dn), calls
    finally:
        handle.remove()


def compare_native(reference, actual):
    assert len(reference) == 12 and reference.keys() <= actual.keys()
    for key, value in reference.items():
        torch.testing.assert_close(actual[key], value, rtol=0, atol=0, msg=key)
    assert all(torch.isfinite(value).all() for value in actual.values())


def check_training(native, variant, dtype, device='cpu'):
    preds, batch, dn = fixture(dtype, device)
    amp_dtype = torch.float16 if device == 'cuda' else torch.bfloat16
    with torch.autocast(device, dtype=amp_dtype, enabled=dtype == amp_dtype):
        reference, base_matches = run_recorded(native, preds, batch, dn)
        actual, matches = run_recorded(variant, preds, batch, dn)
    compare_native(reference, actual)
    assert actual.keys() - reference.keys() == {EXTRA}
    assert matches == base_matches and sorted(layer for layer, _ in matches) == [0, 1, 2, 3]
    assert dict(matches)[3] == [([0, 1, 2], [1, 2, 0]), ([], []), ([0, 1, 2], [4, 5, 3])]
    assert dict(matches)[2][0] == ([0, 1, 4], [1, 2, 0])
    assert all(value.item() > 0 for key, value in reference.items() if key.endswith('_dn'))

    # Native normalized xywh IoU adds 1e-7 to the union. Only GTs 0 and 1 contribute.
    q_full = .125**2 / (.125**2 + 1e-7)
    q_half = .5 * q_full
    expected = .25 * (q_half * 2 + q_full * .125) / 6
    margin = actual[EXTRA]
    torch.testing.assert_close(margin.float(), torch.tensor(expected, device=device), atol=2e-7, rtol=0)
    grads = torch.autograd.grad(margin, (*preds, *dn[:2]), retain_graph=True, allow_unused=True)
    for grad in (grads[0], grads[2], grads[3]):
        assert grad is None or not torch.count_nonzero(grad)
    # This also verifies that gradients skip D2, unselected slots and all inactive rows.
    expected_grad = torch.zeros_like(preds[1])
    for slot, label, weight in [(2, 0, q_half), (0, 1, .5 * q_full)]:
        expected_grad[-1, 0, slot, label] = -.25 * weight / 6
        expected_grad[-1, 0, slot, 7] = .25 * weight / 6
    torch.testing.assert_close(grads[1], expected_grad)
    sum(actual.values()).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (*preds, *dn[:2]))
    print(f'{device} {dtype}: {len(matches)} native assignments, 12 identical terms, '
          f'margin={margin.item():.8f}, expected={expected:.8f}, finite backward')


def check_fallbacks(native, variant):
    preds, batch, dn = fixture(torch.float32)
    disabled = build_loss('decoder_class_margin', nc=10, params={'margin_gain': 0.})
    empty = {'cls': torch.empty(0, dtype=torch.long), 'bboxes': torch.empty(0, 4), 'gt_groups': [0, 0, 0]}
    for name, criterion, outputs, labels, denoising in [
        ('zero gain', disabled, preds, batch, dn),
        ('empty targets', variant, preds, empty, ()),
        ('encoder + D3 validation', variant, tuple(t[[0, -1]] for t in preds), batch, ()),
    ]:
        criterion.train(name != 'encoder + D3 validation')
        with torch.set_grad_enabled(criterion.training):
            reference = native(outputs, labels, *denoising)
            actual = criterion(outputs, labels, *denoising)
        compare_native(reference, actual)
        if name == 'empty targets':
            assert actual.keys() - reference.keys() == {EXTRA} and actual[EXTRA].item() == 0
            sum(actual.values()).backward()
            assert torch.isfinite(outputs[1].grad).all()
            assert all(value.item() == 0 for k, value in actual.items() if 'bbox' in k or 'giou' in k)
        else:
            assert actual.keys() == reference.keys()
        print(f'{name}: identical native objective')


if __name__ == '__main__':
    torch.set_num_threads(2)
    base_path = MODEL_DIR / f'{BASE}.yaml'
    variant_path = MODEL_DIR / f'{BASE}-DecoderClassMargin.yaml'
    graph = yaml.safe_load(variant_path.read_text(encoding='utf-8'))
    assert graph.pop('loss_name') == 'decoder_class_margin'
    assert graph.pop('loss_params') == {'margin_gain': 0.25}
    assert graph == yaml.safe_load(base_path.read_text(encoding='utf-8'))
    native = RTDETR(str(base_path)).model.init_criterion()
    variant = RTDETR(str(variant_path)).model.init_criterion()
    assert type(native.matcher) is type(variant.matcher)
    assert native.matcher.cost_gain == variant.matcher.cost_gain and native.loss_gain == variant.loss_gain
    for dtype in (torch.float32, torch.bfloat16):
        check_training(native, variant, dtype)
    if torch.cuda.is_available():
        check_training(native, variant, torch.float16, 'cuda')
    check_fallbacks(native, variant)
