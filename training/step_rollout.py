import json

import torch
from verl_check_helpers import extract_response_topk_logprobs_with_coverage
from vllm import LLM, SamplingParams


def run():
    with open("inputs.json") as f:
        rows = json.load(f)
    model = LLM(
        model="/dev/shm/enron-qwen",
        tensor_parallel_size=1,
        max_model_len=262144,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        enable_return_routed_experts=True,
        logprobs_mode="processed_logprobs",
        max_logprobs=128,
        enforce_eager=True,
        gpu_memory_utilization=0.8,
        language_model_only=True,
        enable_flashinfer_autotune=False,
    )
    tok = model.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            r["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in rows
    ]
    params = SamplingParams(
        n=4,
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        min_p=0,
        presence_penalty=1.5,
        repetition_penalty=1,
        seed=42,
        logprobs=128,
        flat_logprobs=True,
        max_tokens=256,
    )
    results = model.generate(prompts, params, use_tqdm=False)
    batch = []
    summary = []
    for r, result in zip(rows, results):
        for output in result.outputs:
            sampled, ids, lp, complete = extract_response_topk_logprobs_with_coverage(
                output.logprobs, 128
            )
            assert complete.all()
            n = len(result.prompt_token_ids) + len(output.token_ids) - 1
            routes = torch.tensor(output.routed_experts[:n], dtype=torch.int16)
            assert routes.shape == (n, 40, 8)
            batch.append(
                {
                    "tokens": torch.tensor(
                        result.prompt_token_ids + list(output.token_ids)
                    ),
                    "routes": routes,
                    "q": torch.tensor(lp),
                    "ids": torch.tensor(ids).long(),
                    "old": torch.tensor(sampled),
                }
            )
            summary.append({"id": r["id"], "text": output.text, "positions": n})
    assert len(batch) == 16
    torch.save(batch, "receipts.pt")
    with open("choices.json", "w") as f:
        json.dump(summary, f)


if __name__ == "__main__":
    run()
