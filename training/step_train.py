"""One isolated PiSSA update on the last attention projection. No live weight changes."""

import json
from pathlib import Path

import torch
from ripo_center import seen_before, support_center, token_losses
from torch import nn
from transformers import Qwen3_5MoeForConditionalGeneration
from verl_check_helpers import RouterReplay, RouterReplayAction


class Pissa(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer
        u, s, v = torch.svd_lowrank(layer.weight.detach().float(), q=16, niter=4)
        self.a = nn.Parameter(s.sqrt()[:, None] * v.T)
        self.b = nn.Parameter(u * s.sqrt())
        self.register_buffer("a0", self.a.detach().clone())
        self.register_buffer("b0", self.b.detach().clone())

    def forward(self, x):
        z = x.float()
        change = z @ self.a.T @ self.b.T - z @ self.a0.T @ self.b0.T
        return self.base(x) + change.to(x.dtype)


torch.manual_seed(42)
batch = torch.load("receipts.pt", map_location="cpu", weights_only=True)
records = json.loads(Path("reward.json").read_text())
assert len(records) == len(batch) == 16
adv = torch.zeros(16)
for i in range(0, 16, 4):
    group = records[i : i + 4]
    assert len({x["id"] for x in group}) == 1
    if any(x["reward"] is None for x in group):
        continue
    rew = torch.tensor([x["reward"]["generator"] for x in group])
    adv[i : i + 4] = rew - rew.mean()
print("advantage", adv.tolist(), flush=True)
assert adv.abs().sum() > 0
model, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(
    "/dev/shm/enron-qwen",
    device_map={"": 0},
    dtype=torch.bfloat16,
    local_files_only=True,
    attn_implementation="sdpa",
    use_kernels=False,
    experts_implementation="eager",
    output_loading_info=True,
)
assert not info["missing_keys"], str(info["missing_keys"][:3])
model.eval().requires_grad_(False)
core = model.model.language_model
adapter = Pissa(core.layers[-1].self_attn.o_proj)
core.layers[-1].self_attn.o_proj = adapter
opt = torch.optim.Muon(
    [adapter.a, adapter.b], lr=0.001, momentum=0.95, nesterov=False, weight_decay=0.0
)


def hook(router):
    def forward(module, inputs, outputs):
        logits = outputs[0]
        vals, ids = router.get_replay_topk(logits.float(), 8)
        return logits, vals.softmax(-1).to(logits.dtype), ids

    return forward


routers = [RouterReplay() for _ in core.layers]
for layer, r in zip(core.layers, routers):
    layer.mlp.gate.register_forward_hook(hook(r))
total = sum(len(b["old"]) for b, a in zip(batch, adv) if a != 0)
kept = 0
loss_sum = 0.0
mismatch = []
kl = []
gates = []
from ripo_center import keep

for idx, (b, a) in enumerate(zip(batch, adv)):
    if not a:
        continue
    n = len(b["old"])
    tokens = b["tokens"].cuda()
    routes = b["routes"].cuda().long()
    assert routes.shape == (len(tokens) - 1, 40, 8)
    RouterReplay.clear_global_indices()
    RouterReplay.set_replay_data(routes.unbind(1))
    RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    states = core(input_ids=tokens[None, :-1], use_cache=False).last_hidden_state[
        0, -n:
    ]
    logits = model.lm_head(states).float() / 0.7
    ids = b["ids"].cuda()
    old = b["old"].cuda()
    q = b["q"].cuda()
    actions = tokens[-n:]
    penalty = seen_before(torch.cat((ids, actions[:, None]), 1), actions).float() * (
        1.5 / 0.7
    )
    lp = logits.log_softmax(-1)
    c, shift, m = support_center(lp.gather(-1, ids), q, penalty[:, :-1], penalty[:, -1])
    sampled = lp.gather(1, actions[:, None]).flatten() - shift
    loss = token_losses(sampled, old, a.cuda().expand_as(sampled), c, m > 0)
    assert loss.isfinite().all()
    with torch.no_grad():
        loss_sum += loss.sum().item()
        mismatch.extend((sampled - old).cpu().tolist())
        gates.extend((keep(sampled.exp(), old.exp()) & (m > 0)).cpu().tolist())
        head = (
            (lp.gather(-1, ids) - penalty[:, :-1])
            .masked_fill(~q.isfinite(), -torch.inf)
            .log_softmax(-1)
        )
        kl.extend(
            (q.exp() * (q - head).masked_fill(~q.isfinite(), 0)).sum(-1).cpu().tolist()
        )
    kept += int((loss != 0).sum())
    (loss.sum() / total).backward()
    print("step row", idx, "tokens", n, "loss", loss.sum().item(), flush=True)
norm = torch.nn.utils.clip_grad_norm_(
    [adapter.a, adapter.b], 1.0, error_if_nonfinite=True
)
assert norm > 0
opt.step()
with torch.no_grad():
    delta = (adapter.b @ adapter.a - adapter.b0 @ adapter.a0).norm().item()
    assert 0 < delta < float("inf")
    gap = torch.tensor(mismatch)
    metrics = {
        "teacher/loss": loss_sum / total,
        "mismatch/mean_abs_logprob": gap.abs().mean().item(),
        "mismatch/p95_abs_logprob": gap.abs().quantile(0.95).item(),
        "mismatch/max_abs_logprob": gap.abs().max().item(),
        "mismatch/signed_logprob": gap.mean().item(),
        "mismatch/sampler_to_trainer_kl_on_support": torch.tensor(kl).mean().item(),
        "mismatch/ratio_mean": gap.exp().mean().item(),
        "mismatch/unequal_fraction": (gap != 0).float().mean().item(),
        "ripo/rejected_fraction": 1 - sum(gates) / len(gates),
        "train/gradient_norm": norm.item(),
        "train/update_norm": delta,
        "train/active_tokens": total,
        "train/nonzero_loss_tokens": kept,
        "train/peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    if Path("step.pt").exists():
        old_state = torch.load("step.pt", map_location="cpu", weights_only=True)
        metrics["replay/max_adapter_difference"] = max(
            (v.cpu() - old_state[k]).abs().max().item()
            for k, v in [("a", adapter.a), ("b", adapter.b)]
        )
    Path("metrics.json").write_text(json.dumps(metrics, allow_nan=False))
    torch.save(
        {
            "a": adapter.a.cpu(),
            "b": adapter.b.cpu(),
            "a0": adapter.a0.cpu(),
            "b0": adapter.b0.cpu(),
            "optimizer": opt.state_dict(),
        },
        "replay.pt" if Path("step.pt").exists() else "step.pt",
    )
    stats = {
        "advantage": adv.tolist(),
        "grad_norm": norm.item(),
        "delta_norm": delta,
        "total_tokens": total,
        "nonzero_loss_tokens": kept,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    Path("replay.json" if Path("step.json").exists() else "step.json").write_text(
        json.dumps(stats)
    )
    print(stats)
