"""Standalone CUDA checks against the deployed model's frozen projection."""

import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from ripo_center import correction, keep, seen_before, support_center, token_losses
from safetensors import safe_open
from torch import nn


def check_gradient():
    # Hand-made mixed tail with an exact proportional-tail proxy.
    p = torch.tensor([[0.15, 0.4, 0.2, 0.15, 0.1]], dtype=torch.float64, device="cuda")
    q = torch.cat([p[:, :1] * 0 + 0.6, p[:, 1:] * (0.4 / 0.85)], -1)
    mask = keep(p, q, 0.1)
    assert not mask[0, 0] and mask[0, 1:].any() and not mask[0, 1:].all()
    x = p.log().requires_grad_()
    ids = torch.zeros((1, 1), device=x.device, dtype=torch.long)
    c, mass = correction(x, ids, q[:, :1].log(), delta=0.1)
    exact = (q * mask) / (q * mask).sum()
    torch.testing.assert_close(mass, (q * mask).sum(-1))
    torch.testing.assert_close(torch.autograd.grad(c.sum(), x)[0], exact - p)
    # Dense top-128 with nonempty tail and a rejected sample.
    z = torch.randn(4, 256, device="cuda", requires_grad=True)
    lp = z.log_softmax(-1)
    rollout = lp.detach().clone()
    rollout[:, 0] = 4
    rollout = rollout.log_softmax(-1)
    h, idx = rollout.topk(128)
    c, m = correction(z, idx, h)
    loss = token_losses(lp, rollout, torch.ones_like(lp), c[:, None], m[:, None] > 0)
    assert (loss[:, 0] == 0).all() and (loss[:, 1:] != 0).any()
    grad = torch.autograd.grad(loss[:, 0].sum(), z, retain_graph=True)[0]
    assert not grad.any()
    # A complete, exactly known support should give zero expected gradient.
    full, valid = correction(
        z, torch.arange(256, device=z.device).expand(4, -1), rollout
    )
    losses = token_losses(
        lp, rollout, torch.ones_like(lp), full[:, None], valid[:, None] > 0
    )
    grad = torch.autograd.grad((rollout.exp() * losses).sum(), z)[0]
    assert grad.abs().max() < 1e-6
    empty = torch.tensor([[0.99, 0.01]], device=z.device).log().requires_grad_()
    center, m = correction(
        empty, torch.tensor([[0, 1]], device=z.device), empty.flip(1).detach()
    )
    assert not m.any() and not center.any()
    actions = torch.tensor([3, 2, 3, 3, 9], device=z.device)
    assert seen_before(actions[:, None], actions).flatten().tolist() == [
        False,
        False,
        True,
        True,
        False,
    ]
    # Actual top-p/top-k sampling: 128 slots, at most 20 have mass.
    lp = z.log_softmax(-1)
    top = torch.full((4, 128), -torch.inf, device=z.device)
    top[:, :20] = torch.randn(4, 20, device=z.device)
    top = top.log_softmax(-1)
    penalty = torch.zeros_like(top)
    penalty[:, 1:7] = 1.5 / 0.7
    centered, shift, mass = support_center(lp[:, :128], top, penalty, penalty[:, 1])
    target = (z[:, :20] - penalty[:, :20]).log_softmax(-1)
    torch.testing.assert_close(lp[:, 1] - shift, target[:, 1])
    gate = keep(target.detach().exp(), top[:, :20].exp())
    assert gate.any() and not gate.all()
    dense = top[:, :20].exp() * gate
    expected = (dense * target).sum(-1) / dense.sum(-1)
    torch.testing.assert_close(centered, expected)
    loss = token_losses(
        target,
        top[:, :20],
        torch.ones_like(target),
        centered[:, None],
        mass[:, None] > 0,
    )
    g = torch.autograd.grad((loss * top[:, :20].exp()).sum(), z)[0]
    assert g.abs().max() < 1e-6
    print("mask and gradient checks passed")


def trial(weight, kind):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="cuda")
    layer.weight.data.copy_(weight)
    model = get_peft_model(
        nn.Sequential(layer),
        LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["0"],
            init_lora_weights="pissa_niter_4" if kind == "pissa" else True,
            use_dora=kind == "dora",
        ),
    )
    if kind == "pissa":
        proj = model.base_model.model[0]
        a0 = proj.lora_A.default.weight.detach().clone()
        b0 = proj.lora_B.default.weight.detach().clone()
    params = [p for p in model.parameters() if p.requires_grad]
    matrices = [p for p in params if p.ndim == 2]
    vectors = [p for p in params if p.ndim == 1]
    assert len(matrices) == 2 and len(vectors) == int(kind == "dora")
    optimizers = [torch.optim.Muon(matrices, lr=0.001, weight_decay=0)]
    if vectors:
        optimizers.append(torch.optim.AdamW(vectors, lr=0.0001))
    x = torch.randn(8, weight.shape[1], device="cuda")
    reference = x @ weight.T
    initial = model(x)
    error = (initial - reference).norm() / reference.norm()
    assert error < 1e-4
    lp = initial.log_softmax(-1)
    q = lp.detach()
    h, ids = q.topk(128)
    center, mass = correction(initial, ids, h)
    chosen = q.argmax(-1, keepdim=True)
    rewards = torch.tensor(
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], device=x.device
    ).view(2, 4)
    adv = (rewards - rewards.mean(-1, keepdim=True)).flatten()
    loss = token_losses(
        lp.gather(-1, chosen).flatten(),
        q.gather(-1, chosen).flatten(),
        adv,
        center,
        mass > 0,
    ).mean()
    loss.backward()
    for opt in optimizers:
        opt.step()
    updated = model(x).detach()
    assert torch.isfinite(updated).all() and not torch.equal(updated, initial)
    if kind == "pissa":
        # Convert the update to a standard adapter against the original base.
        a = torch.cat([proj.lora_A.default.weight, a0])
        b = torch.cat([proj.lora_B.default.weight, -b0], 1)
        converted = reference + (x @ a.T) @ b.T * proj.scaling["default"]
        assert (converted - updated).norm() / updated.norm() < 1e-4
        print("PiSSA conversion rank", a.shape[0])
    merged = model.merge_and_unload()(x)
    merge_error = (merged - updated).norm() / updated.norm()
    assert merge_error < 1e-4
    print(kind, "relative initial and merge errors", error.item(), merge_error.item())


if __name__ == "__main__":
    torch.manual_seed(42)
    check_gradient()
    root = Path("/dev/shm/enron-qwen")
    key = "model.language_model.layers.11.self_attn.o_proj.weight"
    shard = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ][key]
    with safe_open(root / shard, framework="pt") as f:
        w = f.get_tensor(key).cuda().float()
    print(key, w.shape)
    for kind in ["lora", "pissa", "dora"]:
        trial(w, kind)
