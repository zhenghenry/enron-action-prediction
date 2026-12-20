"""Emit a dedicated veRL v0.10.0 patch without changing the input checkout."""

import difflib
import sys
from pathlib import Path

base = Path(sys.argv[1])


def edit(path, changes):
    original = (base / path).read_text()
    text = original
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected veRL source at {path}: {before}")
        text = text.replace(before, after)
    compile(text, path, "exec")
    print(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                text.splitlines(True),
                fromfile="a/" + path,
                tofile="b/" + path,
            )
        ),
        end="",
    )


edit(
    "verl/experimental/agent_loop/single_turn_agent_loop.py",
    [
        (
            "        output: AgentLoopOutput = AgentLoopOutput(",
            """        if self.rollout_config.topk_log_probs and output.extra_fields.get("response_topk_ids") is not None:
            output.extra_fields["ripo_temperature"] = self.rollout_config.temperature
            if not self.rollout_config.enable_rollout_routing_replay:
                raise RuntimeError("R3 rollout capture must be enabled")
            if (output.routed_experts is None or
                len(output.routed_experts) < len(prompt_ids) + len(response_ids) - 1):
                raise RuntimeError("Missing rollout expert indices")
        output: AgentLoopOutput = AgentLoopOutput(""",
        )
    ],
)

edit(
    "verl/trainer/ppo/score_centering.py",
    [
        (
            "    rollout_correction = config.policy_loss.rollout_correction\n    weight_fn = score_centering_weight_fn(",
            """    rollout_correction = config.policy_loss.rollout_correction
    if (config.strategy != "megatron" or student_logits is None or
        torch.distributed.get_world_size(process_group) != 1 or topk_ids.shape[-1] != 128):
        raise RuntimeError("RIPO centering requires TP=1 Megatron logits and 128 sampler entries")
    if (rollout_correction.get("rollout_is") is not None or rollout_correction.get("rollout_rs") is not None
        or not rollout_correction.get("bypass_mode") or rollout_correction.get("loss_type") != "reinforce"):
        raise RuntimeError("Disable all additional IS or rejection weights")
    if data.get("routed_experts") is None or config.megatron.router_replay.mode != "R3":
        raise RuntimeError("Missing R3 indices on training batch")
    weight_fn = score_centering_weight_fn(""",
        ),
        (
            """    correction, log_support_mass, sampler_head_mass, train_head_mass = score_centering_auto_correction(
        train_head_log_probs, topk_log_probs.squeeze(0), weight_fn, complete
    )""",
            """    from verl.trainer.ppo.ripo_center import support_center
    penalties, *_ = preprocess_thd_engine(data["ripo_penalties"], pre_process=True, **thd_kwargs)
    penalties = penalties.squeeze(0)
    sampler_lp = topk_log_probs.squeeze(0).float()
    # Padded rows have zero training mask, but must remain numerically finite.
    correction, log_support_mass, kept_mass = support_center(
        train_head_log_probs, sampler_lp, penalties[:, :-1], penalties[:, -1]
    )
    sampler_head_mass = sampler_lp.exp().sum(-1)
    train_head_mass = train_head_log_probs.detach().float().masked_fill(
        ~sampler_lp.isfinite(), -torch.inf).exp().sum(-1)""",
        ),
        (
            '        "sc_correction": correction.unsqueeze(0),',
            """        "sc_kept_mass": kept_mass.unsqueeze(0),
        "sc_correction": correction.unsqueeze(0),""",
        ),
    ],
)

edit(
    "verl/workers/utils/losses.py",
    [
        (
            '            "sc_correction",',
            '            "sc_correction",\n            "sc_kept_mass",',
        ),
        (
            '    policy_loss_kwargs = {"sc_correction": sc_outputs["sc_correction"]} if sc_outputs else {}',
            """    policy_loss_kwargs = {"sc_correction": sc_outputs["sc_correction"]} if sc_outputs else {}
    if sc_outputs:
        from verl.trainer.ppo.ripo_center import keep
        accepted = keep(log_prob.detach().float().exp(), old_log_prob.detach().float().exp())
        accepted = accepted & (sc_outputs["sc_kept_mass"] > 0)
        # Gate the complete centered term. Preserve the original response token denominator.
        advantages = advantages.masked_fill(~accepted, 0.0)
        metrics["actor/ripo_rejected"] = Metric(
            value=(response_mask & ~accepted).sum().float() / response_mask.sum().clamp_min(1),
            aggregation=AggregationType.MEAN,
        )""",
        ),
    ],
)

edit(
    "verl/trainer/ppo/v1/agent_loop_tq.py",
    [
        (
            "            repetition_penalty=1.0,",
            """            repetition_penalty=1.0,
            presence_penalty=1.5,
            min_p=0.0,""",
        )
    ],
)
edit(
    "verl/experimental/agent_loop/agent_loop.py",
    [
        (
            '            output["rollout_support_complete"] = complete',
            """            output["rollout_support_complete"] = complete
            from verl.trainer.ppo.ripo_center import seen_before
            if not response_complete.all():
                raise RuntimeError("Expected complete top-20 support in 128 slots")
            heads = output["rollout_topk_ids"]
            ids = heads[start:start+len(response_topk_ids)].long()
            q = output["rollout_topk_log_probs"][start:start+len(response_topk_ids)]
            if not torch.allclose(q.exp().sum(-1), torch.ones(len(ids)), atol=1e-4):
                raise RuntimeError("Sampler logprobs do not sum to one")
            actions = output["responses"].long()
            joined = torch.cat([ids, actions[:, None]], dim=-1)
            temp = float(extra_fields.pop("ripo_temperature"))
            buf = torch.zeros((len(heads), heads.shape[-1]+1), dtype=torch.float32)
            buf[start:start+len(ids)] = seen_before(joined, actions).float() * (1.5/temp)
            output["ripo_penalties"] = buf""",
        )
    ],
)
edit(
    "verl/trainer/ppo/padding_utils.py",
    [
        (
            '        template_sample["rollout_topk_ids"] = ids',
            """        template_sample["rollout_topk_ids"] = ids
        if "ripo_penalties" in template_sample:
            template_sample["ripo_penalties"] = torch.zeros((sequence_length, ids.shape[-1]+1))""",
        )
    ],
)
