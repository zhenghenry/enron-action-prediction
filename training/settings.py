"""Hydra override fragments for separate single-role jobs. No training on import."""

import sys
from pathlib import Path


def overrides(role):
    if role not in ("predictor", "generator"):
        raise ValueError(role)
    thinking = role == "predictor"
    budget = 32768 if thinking else 256
    return [
        "model_engine=megatron",
        "trainer.use_v1=true",
        "trainer.v1.trainer_mode=separate_async",
        "trainer.nnodes=1",
        "trainer.n_gpus_per_node=1",
        "actor_rollout_ref.rollout.nnodes=1",
        "actor_rollout_ref.rollout.n_gpus_per_node=1",
        "actor_rollout_ref.hybrid_engine=false",
        "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
        "trainer.v1.separate_async.parameter_sync_step=4",
        "data.train_batch_size=16",
        "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.model.path=Qwen/Qwen3.6-35B-A3B",
        "actor_rollout_ref.model.lora.rank=16",
        "actor_rollout_ref.model.lora.alpha=16",
        "actor_rollout_ref.model.lora.target_modules=[linear_proj]",
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
        "actor_rollout_ref.actor.megatron.sequence_parallel=false",
        "actor_rollout_ref.actor.megatron.router_replay.mode=R3",
        "actor_rollout_ref.rollout.enable_rollout_routing_replay=true",
        "actor_rollout_ref.actor.optim.optimizer=muon",
        "actor_rollout_ref.actor.optim.use_layer_wise_distributed_optimizer=true",
        "actor_rollout_ref.actor.optim.muon_match_adamw_update_rms=true",
        "actor_rollout_ref.actor.optim.muon_split_qkv=false",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.89",
        "actor_rollout_ref.rollout.max_model_len=262144",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=262144",
        f"data.max_response_length={budget}",
        f"data.max_prompt_length={262144 - budget}",
        f"+data.apply_chat_template_kwargs.enable_thinking={str(thinking).lower()}",
        "actor_rollout_ref.rollout.n=4",
        f"actor_rollout_ref.rollout.temperature={1.0 if thinking else 0.7}",
        f"actor_rollout_ref.rollout.top_p={0.95 if thinking else 0.8}",
        "actor_rollout_ref.rollout.top_k=20",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        "actor_rollout_ref.rollout.logprobs_mode=processed_logprobs",
        "actor_rollout_ref.rollout.topk_log_probs=128",
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=false",
        "algorithm.rollout_correction.score_centering=true",
        "algorithm.rollout_correction.bypass_mode=true",
        "algorithm.rollout_correction.loss_type=reinforce",
        "algorithm.rollout_correction.rollout_is=null",
        "algorithm.rollout_correction.rollout_rs=null",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        "actor_rollout_ref.actor.use_kl_loss=false",
        "actor_rollout_ref.actor.entropy_coeff=0",
    ]


if __name__ == "__main__":
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(
        config_dir=str(Path(sys.argv[1]).resolve() / "verl/trainer/config"),
        version_base=None,
    ):
        for role in ("generator", "predictor"):
            cfg = compose(config_name="ppo_trainer", overrides=overrides(role))
            assert cfg.actor_rollout_ref.actor.megatron.router_replay.mode == "R3"
            assert cfg.actor_rollout_ref.rollout.enable_rollout_routing_replay
            assert cfg.actor_rollout_ref.actor.optim.optimizer == "muon"
            assert cfg.actor_rollout_ref.rollout.topk_log_probs == 128
            assert cfg.data.apply_chat_template_kwargs.enable_thinking == (
                role == "predictor"
            )
            assert cfg.data.max_prompt_length + cfg.data.max_response_length == 262144
            assert not cfg.algorithm.norm_adv_by_std_in_grpo
            print(role, "Hydra composition passed")
