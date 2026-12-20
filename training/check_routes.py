"""Smoke-test the two rollout receipts jointly on an isolated vLLM worker."""

import torch
from verl_check_helpers import (
    RouterReplay,
    RouterReplayAction,
    extract_response_topk_logprobs_with_coverage,
)
from vllm import LLM, SamplingParams


def main():
    model = LLM(
        model="/dev/shm/enron-qwen",
        tensor_parallel_size=1,
        max_model_len=262144,
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        enable_return_routed_experts=True,
        logprobs_mode="processed_logprobs",
        max_logprobs=128,
        enforce_eager=True,
        gpu_memory_utilization=0.78,
        language_model_only=True,
        enable_flashinfer_autotune=False,
    )
    tokenizer = model.get_tokenizer()
    for role, thinking in [("generator", False), ("predictor", True)]:
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Pick one of these three numbers and return it: 1, 2, 3.",
                }
            ],
            tokenize=False,
            enable_thinking=thinking,
            add_generation_prompt=True,
        )
        sampling = SamplingParams(
            temperature=1.0 if thinking else 0.7,
            top_k=20,
            top_p=0.95 if thinking else 0.8,
            min_p=0,
            presence_penalty=1.5,
            repetition_penalty=1,
            seed=42,
            logprobs=128,
            flat_logprobs=True,
            max_tokens=32,
        )
        result = model.generate([prompt], sampling, use_tqdm=False)[0]
        out = result.outputs[0]
        routes = out.routed_experts
        n = len(result.prompt_token_ids) + len(out.token_ids) - 1
        print(
            role,
            "expected positions",
            n,
            "routes",
            None if routes is None else routes.shape,
            flush=True,
        )
        assert routes is not None and routes.shape[0] >= n and routes.shape[-1] == 8
        assert routes.min() >= 0 and routes.max() < 256
        sampled, ids, lp, complete = extract_response_topk_logprobs_with_coverage(
            out.logprobs, 128
        )
        assert complete.all() and len(sampled) == len(out.token_ids)
        assert torch.tensor(lp).isfinite().sum(-1).max() <= 20
        print(role, "complete support", ids.shape, flush=True)
        RouterReplay.router_instances.clear()
        replay = [RouterReplay() for _ in range(routes.shape[1])]
        targets = torch.tensor(routes[:n], device="cuda", dtype=torch.long).unbind(1)
        RouterReplay.set_replay_data(targets)
        for phase in [
            RouterReplayAction.REPLAY_FORWARD,
            RouterReplayAction.REPLAY_BACKWARD,
        ]:
            RouterReplay.set_global_router_replay_action(phase)
            for layer, target in zip(replay, targets):
                scores = torch.randn(n, 256, device="cuda", requires_grad=True)
                values, indices = layer.get_replay_topk(scores, 8)
                assert torch.equal(indices, target)
                values.sum().backward()
                assert torch.equal(
                    scores.grad,
                    torch.zeros_like(scores).scatter_add_(
                        1, target, torch.ones_like(values)
                    ),
                )
        print(role, "expert forward and backward index checks passed", flush=True)


if __name__ == "__main__":
    main()
