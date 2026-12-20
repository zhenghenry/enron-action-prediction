from predict import sampling
from training.settings import overrides


def test_qwen_settings():
    for role in ("generator", "predictor", "judge"):
        opts = sampling(role)
        assert opts["chat_template_kwargs"]["enable_thinking"] == (role == "predictor")
        assert opts["presence_penalty"] == 1.5 and opts["top_k"] == 20
        if role == "judge":
            continue
        cfg = dict(arg.split("=", 1) for arg in overrides(role))
        rollout = "actor_rollout_ref.rollout."
        for field in ("temperature", "top_p", "top_k"):
            assert float(cfg[rollout + field]) == opts[field]
        assert cfg[rollout + "topk_log_probs"] == "128"
        assert cfg[rollout + "enable_rollout_routing_replay"] == "true"
        assert cfg["actor_rollout_ref.actor.megatron.router_replay.mode"] == "R3"
        assert cfg["algorithm.rollout_correction.rollout_is"] == "null"
        assert cfg["algorithm.norm_adv_by_std_in_grpo"] == "false"
        assert cfg["algorithm.adv_estimator"] == "grpo"
