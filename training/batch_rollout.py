"""One generator snapshot per process. File IPC over SSH, receipts stay on H200."""

import json
import sys
import time
from pathlib import Path

import torch
from verl_check_helpers import extract_response_topk_logprobs_with_coverage
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


def update(model):
    state = torch.load("previous.pt", map_location="cpu", weights_only=True)
    matches = [
        p
        for name, p in model.named_parameters()
        if name.endswith("layers.39.self_attn.o_proj.weight")
    ]
    assert len(matches) == 1
    w = matches[0]
    with torch.no_grad():
        diff = state["b"] @ state["a"] - state["b0"] @ state["a0"]
        assert diff.shape == w.shape
        # Install an additive branch to avoid rounding small updates away in BF16.
        proj = next(
            m
            for name, m in model.named_modules()
            if name.endswith("layers.39.self_attn.o_proj")
        )
        a, b, a0, b0 = [state[k].to(w.device) for k in ("a", "b", "a0", "b0")]

        def add(_, args, out):
            z = args[0].float()
            delta = (z @ a.T) @ b.T - (z @ a0.T) @ b0.T
            if isinstance(out, tuple):
                return (out[0] + delta.to(out[0].dtype), *out[1:])
            return out + delta.to(out.dtype)

        proj.register_forward_hook(add)
    return diff.norm().item()


class AdapterWorker:
    def install_selector(self):
        return update(self.model_runner.model)


def run():
    step = int(sys.argv[1])
    validation = "--validation" in sys.argv
    busy = 0.0
    model = LLM(
        worker_extension_cls="batch_rollout.AdapterWorker",
        model="/dev/shm/enron-qwen",
        max_model_len=262144,
        max_num_seqs=48,
        max_num_batched_tokens=8192,
        enable_return_routed_experts=True,
        logprobs_mode="processed_logprobs",
        max_logprobs=128,
        enforce_eager=True,
        gpu_memory_utilization=0.84,
        language_model_only=True,
        enable_flashinfer_autotune=False,
    )
    if step > 1:
        assert model.collective_rpc("install_selector")[0] > 0
    tok = model.get_tokenizer()
    Path("ready").touch()
    last = time.time()
    while not Path("stop").exists() and time.time() - last < 3600:
        jobs = sorted(Path(".").glob("in-*.json"))
        if not jobs:
            time.sleep(0.3)
            continue
        begin = time.monotonic()
        job = jobs[0]
        rows = json.loads(job.read_text())
        result = {}
        for row in rows:
            k = row["id"]
            prompt = tok.apply_chat_template(
                row["prompt"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            idx = "(" + "|".join(map(str, range(row["count"]))) + ")"
            regex = r"\[(" + idx + "(," + idx + "){0,2})?" + r"\]"
            params = SamplingParams(
                n=1 if validation else 32,
                temperature=0.7,
                top_k=20,
                top_p=0.8,
                min_p=0,
                presence_penalty=1.5,
                repetition_penalty=1,
                seed=(int(k[:7], 16) + (0 if validation else step) * 104729),
                logprobs=128,
                flat_logprobs=True,
                max_tokens=256,
                structured_outputs=StructuredOutputsParams(regex=regex),
            )
            response = model.generate([prompt], params, use_tqdm=False)[0]
            if validation:
                result[k] = [json.loads(response.outputs[0].text)]
                continue
            choices = []
            batch = []
            for o in response.outputs:
                sampled, ids, lp, complete = (
                    extract_response_topk_logprobs_with_coverage(o.logprobs, 128)
                )
                assert complete.all()
                tokens = torch.tensor(response.prompt_token_ids + list(o.token_ids))
                routes = torch.as_tensor(
                    o.routed_experts[: len(tokens) - 1], dtype=torch.int16
                )
                assert routes.shape == (len(tokens) - 1, 40, 8)
                batch.append(
                    dict(
                        tokens=tokens,
                        routes=routes,
                        q=torch.tensor(lp),
                        ids=torch.tensor(ids).long(),
                        old=torch.tensor(sampled),
                    )
                )
                choices.append(json.loads(o.text))
            assert len(batch) == 32
            torch.save(batch, k + ".pt")
            result[k] = choices
        Path("writing").write_text(json.dumps(result))
        Path("writing").replace(job.name.replace("in-", "out-"))
        job.unlink()
        busy += time.monotonic() - begin
        Path("rollout-time.txt").write_text(str(busy))
        if validation:
            break
        last = time.time()


if __name__ == "__main__":
    run()
