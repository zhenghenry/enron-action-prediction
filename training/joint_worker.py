"""Role-specific rollout worker. Only final actions and numeric summaries leave the host."""

import json, sys, time, hashlib, os
from pathlib import Path
import torch
from history_policy import selection_regex, valid

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from verl_check_helpers import extract_response_topk_logprobs_with_coverage


def receipt(response, o):
    sampled, ids, q, complete = extract_response_topk_logprobs_with_coverage(
        o.logprobs, 128
    )
    assert complete.all()
    tokens = torch.tensor(
        list(response.prompt_token_ids) + list(o.token_ids), dtype=torch.int32
    )
    routes = torch.as_tensor(o.routed_experts[: len(tokens) - 1])
    assert (
        routes.shape == (len(tokens) - 1, 40, 8)
        and int(routes.min()) >= 0
        and int(routes.max()) < 256
    ), (routes.shape, len(tokens), routes.dtype, int(routes.min()), int(routes.max()))
    # Exactly compact the padded negative-infinity entries for top-k=20 sampling.
    assert torch.isneginf(torch.from_numpy(q[:, 20:])).all()
    return dict(
        tokens=tokens,
        routes=routes.to(torch.uint8).contiguous().clone(),
        q=torch.tensor(q[:, :20]),
        ids=torch.tensor(ids[:, :20], dtype=torch.int32),
        old=torch.tensor(sampled),
    )


def teacher_force(llm, tok, rows):
    requests = []
    for r in rows:
        prefix = tok.apply_chat_template(
            r["messages"],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        prompt = tok.encode(prefix, add_special_tokens=False)
        answer = tok.encode(r["target"], add_special_tokens=False)
        requests.append({"prompt_token_ids": prompt + answer})
    res = llm.generate(
        requests,
        SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0),
        use_tqdm=False,
    )
    vals = []
    for r, x in zip(rows, res):
        answer = tok.encode(r["target"], add_special_tokens=False)
        lp = [l[t].logprob for l, t in zip(x.prompt_logprobs[-len(answer) :], answer)]
        vals.append(sum(lp) / len(lp))
    return vals


def sample(llm, tok, rows, role, step, evaluation):
    predict = role == "predictor"
    prompts = []
    params = []
    for r in rows:
        if "history_limit" in r and (predict or not evaluation or step != 25):
            raise ValueError(
                "History cap override restricted to step 25 selector evaluation"
            )
        prompts.append(
            tok.apply_chat_template(
                r["messages"],
                tokenize=False,
                enable_thinking=predict,
                add_generation_prompt=True,
            )
        )
        if predict:
            structure = StructuredOutputsParams(json_object=True)
        else:
            structure = StructuredOutputsParams(
                regex=selection_regex(
                    r["count"],
                    os.getenv("REQUIRE_HISTORY") == "1",
                    r.get("history_limit", 3),
                )
            )
        # Pair evaluation with and without retrieved mail using the same random stream.
        seed_key = r["id"].removesuffix("base") if evaluation and predict else r["id"]
        seed = int(hashlib.sha256(seed_key.encode()).hexdigest()[:7], 16) + (
            0 if evaluation else step * 104729
        )
        params.append(
            SamplingParams(
                n=1 if evaluation else r["n"],
                temperature=1.0 if predict else 0.7,
                top_k=20,
                top_p=0.95
                if predict
                else float(os.environ.get("SELECTOR_TOP_P", "0.8")),
                min_p=0,
                presence_penalty=1.5,
                repetition_penalty=1,
                seed=seed,
                logprobs=None if evaluation else 128,
                flat_logprobs=True,
                _detokenize_logprobs=False,
                max_tokens=32768 if predict else 256,
                structured_outputs=structure,
            )
        )
    result = {}
    responses = llm.generate(prompts, params, use_tqdm=False)
    for r, response, prompt, param in zip(rows, responses, prompts, params):
        if not predict and os.getenv("REQUIRE_HISTORY") == "1":
            # Re-sample invalid (e.g. duplicate) selections. Never patch a sampled
            # action in place: trainer tokens and routes must match the action.
            for attempt in range(4):
                if valid(
                    json.loads(response.outputs[0].text),
                    r["count"],
                    r.get("history_limit", 3),
                ):
                    break
                param.seed += 1
                response = llm.generate([prompt], [param], use_tqdm=False)[0]
        k = r["id"]
        batch = []
        values = []
        assert len(response.outputs) == (1 if evaluation else r["n"])
        for o in sorted(response.outputs, key=lambda a: a.index):
            if not evaluation:
                batch.append(receipt(response, o))
            if predict:
                reasoning, sep, final = o.text.partition("</think>")
                if o.finish_reason == "stop" and not (sep and reasoning.strip()):
                    raise ValueError("Missing thinking output")
                try:
                    actions = json.loads(final)["actions"]
                    if (
                        not actions
                        or not isinstance(actions, list)
                        or any(
                            not isinstance(a["details"], str)
                            or a["type"]
                            not in r["messages"][0]["content"]
                            .split("Allowed types: ")[1]
                            .split(", ")
                            for a in actions
                        )
                    ):
                        raise ValueError()
                except (KeyError, TypeError, ValueError):
                    actions = None
                values.append(
                    dict(
                        actions=actions,
                        tokens=len(o.token_ids),
                        thinking=bool(sep),
                        truncated=o.finish_reason != "stop",
                    )
                )
            else:
                draw = json.loads(o.text)
                if os.getenv("REQUIRE_HISTORY") == "1" and not valid(
                    draw, r["count"], r.get("history_limit", 3)
                ):
                    raise ValueError("Invalid history selection")
                values.append(draw)
        if not evaluation:
            torch.save(batch, k + ".pt")
        result[k] = values
    return result


def main():
    role, step = sys.argv[1], int(sys.argv[2])
    llm = LLM(
        worker_extension_cls="batch_rollout.AdapterWorker",
        model="/dev/shm/enron-qwen",
        max_model_len=262144,
        max_num_seqs=160,
        max_num_batched_tokens=8192,
        enable_return_routed_experts=True,
        logprobs_mode="processed_logprobs",
        max_logprobs=128,
        enforce_eager=True,
        gpu_memory_utilization=0.87,
        language_model_only=True,
        enable_flashinfer_autotune=False,
        reasoning_parser="qwen3" if role == "predictor" else "",
    )
    if Path("previous.pt").exists():
        assert llm.collective_rpc("install_selector")[0] > 0
    elif step != 1:
        raise ValueError("Missing previous snapshot")
    tok = llm.get_tokenizer()
    Path("ready").touch()
    if "--continuous" in sys.argv:
        from continuous import serve

        return serve(llm, tok, step, receipt)
    last = time.monotonic()
    while not Path("stop").exists() and time.monotonic() - last < 14400:
        jobs = sorted(Path(".").glob("in-*.json"))
        if not jobs:
            time.sleep(0.15)
            continue
        job = jobs[0]
        data = json.loads(job.read_text())
        start = time.monotonic()
        rows = data["rows"]
        result = (
            teacher_force(llm, tok, rows)
            if data.get("prefill")
            else sample(llm, tok, rows, role, step, data.get("eval", False))
        )
        Path("writing").write_text(
            json.dumps(
                dict(result=result, seconds=time.monotonic() - start), allow_nan=False
            )
        )
        Path("writing").replace(job.name.replace("in-", "out-"))
        job.unlink()
        last = time.monotonic()


if __name__ == "__main__":
    main()
