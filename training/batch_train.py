"""Generator update on a complete, dynamically sampled batch."""

import time

started = time.monotonic()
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

import sys

from ripo_center import keep

groups = json.loads(Path("groups.json").read_text())
assert len(groups) == (1 if "--test" in sys.argv else 256)
total = 0


def stream():
    for k, scores in groups.items():
        rows = torch.load(k + ".pt", map_location="cpu", weights_only=True)
        assert len(rows) == len(scores) == 32 and max(scores) > min(scores)
        adv = torch.tensor(scores, dtype=torch.float64)
        adv = (adv - adv.mean()).float()
        # Repeated draws with identical routes, sampler and tokens contribute multiplicity.
        bins = {}
        for b, a in zip(rows, adv):
            key = tuple(b["tokens"][-len(b["old"]) :].tolist())
            bucket = bins.setdefault(key, [])
            for entry in bucket:
                if a == entry[1] and all(
                    torch.equal(v, entry[0][name]) for name, v in b.items()
                ):
                    entry[2] += 1
                    break
            else:
                bucket.append([b, a, 1])
        for bucket in bins.values():
            yield from bucket


for k in groups:
    total += sum(
        len(b["old"])
        for b in torch.load(k + ".pt", map_location="cpu", weights_only=True)
    )
model, info = Qwen3_5MoeForConditionalGeneration.from_pretrained(
    "/dev/shm/enron-qwen",
    device_map={"": 0},
    dtype=torch.bfloat16,
    local_files_only=True,
    attn_implementation="sdpa",
    use_kernels=False,
    experts_implementation="grouped_mm",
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


if Path("previous.pt").exists():
    prev = torch.load("previous.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for k in ["a", "b", "a0", "b0"]:
            getattr(adapter, k).copy_(prev[k])
    opt.load_state_dict(prev["optimizer"])
saved = {}


def capture(module, args):
    saved["residual"] = args[0].detach()


core.layers[-1].input_layernorm.register_forward_pre_hook(capture)


def branch(module, args, out):
    saved["base"] = module.base(args[0]).detach()


adapter.register_forward_hook(branch)
refkl = []


def hook(router):
    def forward(module, inputs, outputs):
        logits = outputs[0]
        vals, ids = router.get_replay_topk(logits.float(), 8)
        return logits, vals.softmax(-1).to(logits.dtype), ids

    return forward


routers = [RouterReplay() for _ in core.layers]
for layer, r in zip(core.layers, routers):
    layer.mlp.gate.register_forward_hook(hook(r))
kept = 0
loss_sum = 0.0
mismatch = []
kl = []
gates = []


for idx, (b, a, count) in enumerate(stream()):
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
        # Evaluate base distribution on the same tokens and fixed expert indices.
        layer = core.layers[-1]
        residual = (saved["residual"] + saved["base"])[:, -n:]
        routers[-1].set_target_indices(routes[-n:, -1])
        base = core.norm(residual + layer.mlp(layer.post_attention_layernorm(residual)))
        ref_lp = (model.lm_head(base[0]).float() / 0.7).log_softmax(-1)
        refkl.extend((lp.exp() * (lp - ref_lp)).sum(-1).cpu().tolist() * count)
        loss_sum += loss.sum().item() * count
        mismatch.extend((sampled - old).cpu().tolist() * count)
        gates.extend((keep(sampled.exp(), old.exp()) & (m > 0)).cpu().tolist() * count)
        head = (
            (lp.gather(-1, ids) - penalty[:, :-1])
            .masked_fill(~q.isfinite(), -torch.inf)
            .log_softmax(-1)
        )
        kl.extend(
            (q.exp() * (q - head).masked_fill(~q.isfinite(), 0)).sum(-1).cpu().tolist()
            * count
        )
    kept += int((loss != 0).sum()) * count
    (loss.sum() * count / total).backward()
    if idx % 25 == 0:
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
        "teacher/reference_kl_fixed_routes": sum(refkl) / len(refkl),
        "teacher/loss": loss_sum / total,
        "timing/trainer_process_s": time.monotonic() - started,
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

    assert len(gap) == len(refkl) == total
    torch.save(
        dict(
            a=adapter.a.cpu(),
            b=adapter.b.cpu(),
            a0=adapter.a0.cpu(),
            b0=adapter.b0.cpu(),
            optimizer=opt.state_dict(),
        ),
        "next.pt",
    )
    if not Path("rollout-time.txt").exists() and Path("ready").exists():
        # First rollout predates instrumentation. Preserve event-based spans only.
        ready = Path("ready").stat().st_mtime
        first = min(f.stat().st_mtime for f in Path(".").glob("out-*.json"))
        last = max(f.stat().st_mtime for f in Path(".").glob("out-*.json"))
        end = Path("stop").stat().st_mtime
        metrics.update(
            {
                "timing/trainer_idle_after_ready_s": end - ready,
                "timing/generator_span_including_waits_s": last - ready,
                "timing/scoring_span_including_judge_s": end - first,
                "timing/rollout_tail_wait_s": end - last,
            }
        )
    Path("metrics.json").write_text(json.dumps(metrics, allow_nan=False))
    print(metrics, flush=True)
