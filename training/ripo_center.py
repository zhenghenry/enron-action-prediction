"""Binary RIPO gate with conditional sampler score centering for TP=1."""

import torch
from torch.utils.checkpoint import checkpoint


@torch.no_grad()
def keep(p, q, delta=0.05):
    # Eq. 11, symmetric gate. Multiplication avoids dividing by tiny q.
    return (q > 0) & ((p - q).square() <= delta * q)


def _center(logits, ids, rollout_lp, delta):
    z = logits.float() if logits.dtype != torch.float64 else logits
    with torch.no_grad():
        p = z.softmax(-1)
        head = rollout_lp.to(z.dtype).exp()
        # Exclude the entire original head before masking. Rejected head
        # mass must never be reassigned to unrecorded tokens.
        tail = p.scatter(-1, ids, 0.0)
        mass = tail.sum(-1, keepdim=True)
        remaining = (1 - head.sum(-1, keepdim=True)).clamp_min(0)
        q = tail * (remaining / mass.clamp_min(1e-30))
        q.scatter_(-1, ids, head)
        # Even though q/p is constant on this tail, the RIPO threshold
        # depends on each q_i. A single boolean for the tail is wrong.
        accepted = q * keep(p, q, delta)
        norm = accepted.sum(-1, keepdim=True)
        weights = accepted / norm.clamp_min(1e-30)
    # Use the actual log probability so empty support yields finite zero.
    lp = z.log_softmax(-1)
    correction = (weights * lp.masked_fill(weights == 0, 0)).sum(-1)
    return correction, norm.squeeze(-1)


def correction(logits, ids, rollout_lp, delta=0.05, chunk=16):
    """All tensors are [tokens, vocab or K]. Requires full untruncated logits."""
    if (
        logits.ndim != 2
        or ids.shape != rollout_lp.shape
        or ids.shape[0] != logits.shape[0]
    ):
        raise ValueError("Unaligned head")
    if delta <= 0 or chunk <= 0:
        raise ValueError("Invalid gate settings")
    parts = [
        checkpoint(_center, x, i.long(), q, delta, use_reentrant=False)
        for x, i, q in zip(
            logits.split(chunk), ids.split(chunk), rollout_lp.split(chunk)
        )
    ]
    return tuple(torch.cat(x) for x in zip(*parts))


def token_losses(lp, rollout_lp, advantages, center, nonempty, delta=0.05):
    """Caller applies response mask and divides by original response count."""
    gate = (
        keep(lp.detach().float().exp(), rollout_lp.detach().float().exp(), delta)
        & nonempty
    )
    return torch.where(gate, -advantages.detach() * (lp - center), 0.0)


def seen_before(ids, responses):
    """Presence penalty counts generated tokens strictly before this position."""
    steps = torch.arange(len(responses), device=responses.device)
    tokens, inv = responses.long().unique(sorted=True, return_inverse=True)
    first = torch.full_like(tokens, len(responses))
    first.scatter_reduce_(0, inv, steps, reduce="amin")
    if not len(tokens):
        return torch.zeros_like(ids, dtype=torch.bool)
    loc = torch.searchsorted(tokens, ids.long().contiguous()).clamp_max(len(tokens) - 1)
    return (tokens[loc] == ids) & (first[loc] < steps[:, None])


def support_center(
    train_head_lp, rollout_head_lp, penalty, sampled_penalty, delta=0.05
):
    """Exact for recorded complete support, including top-k + top-p truncation.

    train_head_lp is after temperature and before the presence penalty.
    Penalties are already divided by temperature. Return the log correction
    to subtract from the similarly unpenalized sampled trainer logprob.
    """
    dtype = torch.float64 if train_head_lp.dtype == torch.float64 else torch.float32
    qlp = rollout_head_lp.detach().to(dtype)
    valid = qlp.isfinite()
    lp = (train_head_lp.to(dtype) - penalty).masked_fill(~valid, -torch.inf)
    log_z = lp.logsumexp(-1)
    lp = (lp - log_z[:, None]).masked_fill(~valid, 0.0)
    with torch.no_grad():
        q = qlp.exp()
        kept = q * keep(lp.exp(), q, delta)
        mass = kept.sum(-1)
        weights = kept / mass[:, None].clamp_min(1e-30)
    return (weights * lp).sum(-1), log_z + sampled_penalty, mass
