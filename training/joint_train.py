"""One role update using a frozen batch. The controller publishes both together."""

import time, os
from packing import packs, layout, owns
import hashlib

started = time.monotonic()
import json
from pathlib import Path

import torch
from ripo_center import seen_before, support_center, token_losses
from torch import nn
from mcore_policy import RouterReplay, RouterReplayAction, load


class Pissa(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.enabled = True
        u, s, v = torch.svd_lowrank(layer.weight.detach().float(), q=16, niter=4)
        self.a = nn.Parameter(s.sqrt()[:, None] * v.T)
        self.b = nn.Parameter(u * s.sqrt())
        self.register_buffer("a0", self.a.detach().clone())
        self.register_buffer("b0", self.b.detach().clone())

    def inject(self, module, inputs, outputs):
        if not self.enabled:
            return outputs
        z = inputs[0].float()
        change = z @ self.a.T @ self.b.T - z @ self.a0.T @ self.b0.T
        return (outputs[0] + change.to(outputs[0].dtype), *outputs[1:])


torch.manual_seed(42)

import sys

from ripo_center import keep

groups = json.loads(Path("groups.json").read_text())
role = sys.argv[1]
assert role in ("generator", "predictor")
temp = 0.7 if role == "generator" else 1.0
assert len(groups) > 0
if role == "predictor":
    assert len(groups) == (1 if "--test" in sys.argv else 64)
total = 0
rank = os.getenv("REPLICA", "solo")
share = int(os.getenv("HELPER_PCT", "32"))
assert rank == "solo" or role == "predictor"
parts = [k for i, k in enumerate(groups) if owns(i, rank, share)]
if rank != "solo":
    identity = (
        os.environ["PAIR_JOB"],
        hashlib.sha256(Path("previous.pt").read_bytes()).hexdigest(),
        hashlib.sha256(Path("groups.json").read_bytes()).hexdigest(),
        share,
    )
    part = Path("gradient-" + identity[0] + ".pt")


def stream():
    avg = (
        sum(v[0] for v in groups.values()) / len(groups)
        if role == "generator"
        else None
    )
    for k in parts:
        scores = groups[k]
        rows = torch.load(k + ".pt", map_location="cpu", weights_only=True)
        assert len(rows) == len(scores)
        if role == "predictor":
            assert len(rows) == 32
            rows = [r for r, v in zip(rows, scores) if v is not None]
            scores = [v for v in scores if v is not None]
            assert max(scores) > min(scores)
        adv = torch.tensor(scores, dtype=torch.float64)
        if role == "predictor":
            adv = (adv - adv.mean()).float()
        else:
            assert len(rows) == 1 and len(groups) > 1
            adv = ((adv - avg) * len(groups) / (len(groups) - 1)).float()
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
        for b, score in zip(
            torch.load(k + ".pt", map_location="cpu", weights_only=True), groups[k]
        )
        if score is not None
    )

core = load()
core.post_process = False
core.train()
head_weight = core.output_layer.weight
proj = core.decoder.layers[78].self_attention.linear_proj
adapter = Pissa(proj)
proj.register_forward_hook(adapter.inject)


def project(x):
    return torch.nn.functional.linear(x, head_weight)


def forward(rows):
    offsets, slices = layout(rows)
    inputs = torch.cat([b["tokens"][:-1] for b, a, count in rows]).cuda().long()
    routes = torch.cat([b["routes"] for b, a, count in rows]).cuda().long()
    lengths = [len(b["tokens"]) - 1 for b, a, count in rows]
    packed = None
    if len(rows) > 1:
        from megatron.core.packed_seq_params import PackedSeqParams

        cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=max(lengths),
            max_seqlen_kv=max(lengths),
            total_tokens=offsets[-1],
            pad_between_seqs=False,
        )
    assert routes.shape == (len(inputs), 40, 8)
    RouterReplay.clear_global_indices()
    RouterReplay.set_replay_data(routes.unbind(1))
    RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    pos = (
        torch.cat([torch.arange(n, device="cuda") for n in lengths])
        .view(1, 1, -1)
        .expand(3, 1, -1)
        .contiguous()
    )
    output = core(
        input_ids=inputs[None, :],
        packed_seq_params=packed,
        position_ids=pos,
        attention_mask=None,
        compute_mtp_loss=False,
    )[:, 0]
    return torch.cat([output[sl] for sl in slices])


opt = torch.optim.Muon(
    [adapter.a, adapter.b], lr=0.001, momentum=0.95, nesterov=False, weight_decay=0.0
)


if Path("previous.pt").exists():
    prev = torch.load("previous.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for k in ["a", "b", "a0", "b0"]:
            getattr(adapter, k).copy_(prev[k])
    opt.load_state_dict(prev["optimizer"])
refkl = []
kept = 0
loss_sum = 0.0
mismatch = []
kl = []
gates = []


budget = int(os.getenv("PACK_TOKENS", "0")) if role == "predictor" else 0
pack_count = 0
idx = 0
for reference, rows in packs(stream(), budget, role == "generator"):
    pack_count += 1
    if reference:
        with torch.no_grad():
            adapter.enabled = False
            base = forward(rows)
            adapter.enabled = True
    states = forward(rows)

    def joined(key):
        return torch.cat([b[key] for b, a, count in rows]).cuda()

    ids = joined("ids").long()
    q = joined("q")
    old = joined("old")
    n = len(old)
    sizes = [len(b["old"]) for b, a, count in rows]
    actions = (
        torch.cat([b["tokens"][-len(b["old"]) :] for b, a, count in rows]).cuda().long()
    )
    assert ((ids == actions[:, None]) & q.isfinite()).any(-1).all()
    penalty = torch.cat(
        [seen_before(i, v) for i, v in zip(ids.split(sizes), actions.split(sizes))]
    ).float() * (1.5 / temp)
    adv = torch.cat([a.expand(len(b["old"])) for b, a, count in rows]).cuda()
    mult = torch.cat(
        [torch.full((len(b["old"]),), count) for b, a, count in rows]
    ).cuda()
    count = rows[0][2]
    # Keep the vocabulary projection bounded even on long thinking traces.
    # Accumulate dL/dhidden for all chunks and backpropagate through the backbone once.
    hidden = states.detach().requires_grad_(True)
    rowloss = 0
    for start in range(0, n, 128):
        sl = slice(start, start + 128)
        lp = (project(hidden[sl]).float() / temp).log_softmax(-1)
        head = lp.gather(-1, ids[sl])
        pos = (ids[sl] == actions[sl, None]).long().argmax(-1, keepdim=True)
        sp = penalty[sl].gather(1, pos).flatten()
        c, shift, m = support_center(head, q[sl], penalty[sl], sp)
        sampled = head.gather(1, pos).flatten() - shift
        loss = token_losses(sampled, old[sl], adv[sl], c, m > 0)
        assert loss.isfinite().all()
        ((loss * mult[sl]).sum() / total).backward()
        with torch.no_grad():
            if reference:
                ref_lp = (project(base[sl]).float() / temp).log_softmax(-1)
                refkl.extend((lp.exp() * (lp - ref_lp)).sum(-1).cpu().tolist() * count)
            rowloss += (loss * mult[sl]).sum().item()
            mismatch.extend((sampled - old[sl]).cpu().tolist())
            gates.extend((keep(sampled.exp(), old[sl].exp()) & (m > 0)).cpu().tolist())
            train = (
                (head - penalty[sl])
                .masked_fill(~q[sl].isfinite(), -torch.inf)
                .log_softmax(-1)
            )
            kl.extend(
                (q[sl].exp() * (q[sl] - train).masked_fill(~q[sl].isfinite(), 0))
                .sum(-1)
                .cpu()
                .tolist()
            )
            kept += int(((loss != 0) * mult[sl]).sum())
    states.backward(hidden.grad)
    loss_sum += rowloss
    if idx % 25 < len(rows):
        print("step row", idx, "tokens", n, "loss", rowloss, flush=True)
    idx += len(rows)
    del states, hidden
    if any(c > 1 for _, _, c in rows):
        for values in (kl, gates, mismatch):
            values[-n:] = (
                torch.tensor(values[-n:]).repeat_interleave(mult.cpu()).tolist()
            )
if rank == "helper":
    # Gradients already use the full batch token denominator. The primary
    # sums them before clipping and stepping the restored optimizer once.
    payload = dict(
        identity=identity,
        keys=parts,
        grads=[p.grad.cpu() for p in (adapter.a, adapter.b)],
        mismatch=torch.tensor(mismatch),
        kl=torch.tensor(kl),
        gates=torch.tensor(gates),
        refkl=torch.tensor(refkl),
        kept=kept,
        loss_sum=loss_sum,
        pack_count=pack_count,
        peak=torch.cuda.max_memory_allocated() / 2**30,
        seconds=time.monotonic() - started,
    )
    torch.save(payload, part.with_suffix(".tmp"))
    part.with_suffix(".tmp").replace(part)
    torch.distributed.destroy_process_group()
    sys.exit(0)
wait_start = time.monotonic()
if rank == "primary":
    while not part.exists():
        if part.with_suffix(".failed").exists() or time.monotonic() - wait_start > 600:
            raise RuntimeError("Predictor gradient shard unavailable")
        time.sleep(0.5)
    other = torch.load(part, map_location="cpu", weights_only=True)
    assert other["identity"] == identity
    assert sorted(parts + other["keys"]) == sorted(groups)
    for param, grad in zip((adapter.a, adapter.b), other["grads"]):
        param.grad.add_(grad.to(param.device))
    for name, values in [
        ("kl", kl),
        ("mismatch", mismatch),
        ("refkl", refkl),
        ("gates", gates),
    ]:
        values.extend(other[name].tolist())
    kept += other["kept"]
    loss_sum += other["loss_sum"]
    pack_count += other["pack_count"]
    part.unlink()
wait_s = time.monotonic() - wait_start
assert len(kl) == len(mismatch) == len(gates) == total
if os.getenv("CHECK_GRAD"):
    torch.save([adapter.a.grad.cpu(), adapter.b.grad.cpu()], "packed-grad.pt")
norm = torch.nn.utils.clip_grad_norm_(
    [adapter.a, adapter.b], 1.0, error_if_nonfinite=True
)
assert norm > 0
before_a = adapter.a.detach().clone()
before_b = adapter.b.detach().clone()
opt.step()
with torch.no_grad():
    delta = (adapter.b @ adapter.a - adapter.b0 @ adapter.a0).norm().item()
    # Separate the latest Muon step from cumulative movement since initialization.
    # Factor the difference to avoid subtracting nearly equal large products.
    step_norm = (
        (
            (adapter.b - before_b).float() @ adapter.a.float()
            + before_b.float() @ (adapter.a - before_a).float()
        )
        .norm()
        .item()
    )
    initial_norm = (adapter.b0.float() @ adapter.a0.float()).norm().item()
    assert 0 < delta < float("inf")
    gap = torch.tensor(mismatch)
    metrics = {
        "teacher/reference_kl_fixed_routes": sum(refkl) / len(refkl),
        "teacher/loss": loss_sum / total,
        "timing/trainer_process_s": time.monotonic() - started,
        "mismatch/mean_abs_logprob": gap.abs().mean().item(),
        "mismatch/p95_abs_logprob": gap[:: max(1, (len(gap) + 999999) // 1000000)]
        .abs()
        .quantile(0.95)
        .item(),
        "mismatch/max_abs_logprob": gap.abs().max().item(),
        "mismatch/signed_logprob": gap.mean().item(),
        "mismatch/sampler_to_trainer_kl_on_support": torch.tensor(kl).mean().item(),
        "mismatch/ratio_mean": gap.exp().mean().item(),
        "mismatch/unequal_fraction": (gap != 0).float().mean().item(),
        "ripo/rejected_fraction": 1 - sum(gates) / len(gates),
        "train/gradient_norm": norm.item(),
        "train/learning_rate": opt.param_groups[0]["lr"],
        "train/step_norm": step_norm,
        "train/step_relative_to_initial_pissa": step_norm / initial_norm,
        "train/gradient_clipped": int(norm.item() > 1.0),
        "train/update_norm": delta,
        "train/active_tokens": total,
        "train/packs": pack_count,
        "train/nonzero_loss_tokens": kept,
        "train/peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }

    if rank == "primary":
        metrics.update(
            {
                "train/replicas": 2,
                "train/helper_groups": len(other["keys"]),
                "timing/helper_s": other["seconds"],
                "timing/merge_s": wait_s,
                "train/helper_peak_gib": other["peak"],
            }
        )
    assert len(gap) == total and refkl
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
    metrics["train/reference_tokens"] = len(refkl)
    metrics["train/adapter_params"] = sum(x.numel() for x in adapter.parameters())
    metrics["train/groups"] = len(groups)
    metrics["train/draws"] = sum(
        v is not None for group in groups.values() for v in group
    )
    Path("metrics.json").write_text(json.dumps(metrics, allow_nan=False))
    print(metrics, flush=True)

torch.distributed.destroy_process_group()
