"""A shared queue of predictor prompts, drained independently by the two vLLM engines."""

import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def put(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def parse(o, system):
    reasoning, sep, final = o.text.partition("</think>")
    if o.finish_reason == "stop" and not (sep and reasoning.strip()):
        raise ValueError("Missing predictor thinking trace")
    try:
        actions = json.loads(final)["actions"]
        vocab = system.split("Allowed types: ")[1].split(", ")
        if (
            not actions
            or not isinstance(actions, list)
            or any(
                not isinstance(a["details"], str) or a["type"] not in vocab
                for a in actions
            )
        ):
            raise ValueError()
    except (KeyError, TypeError, ValueError):
        actions = None
    return dict(
        actions=actions,
        tokens=len(o.token_ids),
        thinking=bool(sep),
        truncated=o.finish_reason != "stop",
    )


def serve(llm, tok, step, receipt):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
    import torch

    engine = llm.llm_engine
    root = Path("..") / "stream"
    queue = root / "queue"
    results = root / "results"
    for p in (queue, results, root / "claimed"):
        p.mkdir(exist_ok=True, parents=True)
    pending = {}
    saves = []
    final = RequestOutputKind.FINAL_ONLY

    def submit(k, tag, tokens, params, meta):
        uid = k + "-" + tag
        engine.add_request(uid, {"prompt_token_ids": tokens}, params)
        pending[uid] = (k, tag, meta)

    def encode(messages, think):
        text = tok.apply_chat_template(
            messages, tokenize=False, enable_thinking=think, add_generation_prompt=True
        )
        return tok.encode(text, add_special_tokens=False)

    def admit(row):
        k = row["id"]
        prompt = encode(row["messages"], True)
        seed = int(hashlib.sha256(k.encode()).hexdigest()[:7], 16) + step * 104729
        if row["selected"]:
            target = tok.encode(row["target"], add_special_tokens=False)
            for tag, messages in [("base", row["base"]), ("plus", row["messages"])]:
                submit(
                    k,
                    tag,
                    encode(messages, False) + target,
                    SamplingParams(
                        max_tokens=1,
                        prompt_logprobs=0,
                        temperature=0,
                        output_kind=final,
                    ),
                    target,
                )
        controls = row.get("controls", 0)
        base_prompt = encode(row["base"], True) if controls else None
        for index in range(32 + controls):
            control = index >= 32
            i = index % 32
            params = SamplingParams(
                n=1,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                presence_penalty=1.5,
                repetition_penalty=1.0,
                seed=seed + i,
                logprobs=None if control else 128,
                flat_logprobs=True,
                _detokenize_logprobs=False,
                max_tokens=32768,
                structured_outputs=StructuredOutputsParams(json_object=True),
                output_kind=final,
            )
            submit(
                k,
                "c" + str(i) if control else str(i),
                base_prompt if control else prompt,
                params,
                row["messages"][0]["content"],
            )

    batches = {}
    texts = {}

    def save(response, key):
        k, tag, meta = key
        if tag in ("base", "plus"):
            lp = response.prompt_logprobs[-len(meta) :]
            result = sum(l[t].logprob for l, t in zip(lp, meta)) / len(meta)
        else:
            o = response.outputs[0]
            result = parse(o, meta)
            if tag.startswith("c"):
                put(results / (k + "-" + tag + ".json"), result)
                return
            group = batches.setdefault(k, {})
            group[int(tag)] = receipt(response, o)
            texts.setdefault(k, {})[int(tag)] = o.text
            if len(group) == 32:
                path = root.parent / "predictor" / (k + ".pt")
                tmp = path.with_suffix(".tmp")
                torch.save([group[i] for i in range(32)], tmp)
                tmp.replace(path)
                del batches[k]
                outputs = texts.pop(k)
                try:
                    folder = root / "traces"
                    folder.mkdir(exist_ok=True)
                    trace = dict(
                        prompt=tok.decode(
                            response.prompt_token_ids, skip_special_tokens=False
                        ),
                        responses=[outputs[i] for i in range(32)],
                    )
                    dest = folder / (k + ".json.gz")
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_bytes(
                        gzip.compress(json.dumps(trace).encode(), compresslevel=1)
                    )
                    tmp.replace(dest)
                except Exception as exc:
                    print("Trace unavailable", k, type(exc).__name__, flush=True)
        put(results / (k + "-" + tag + ".json"), result)

    last = 0
    previous = time.monotonic()
    active = 0.0
    counts = 0
    with ThreadPoolExecutor(1) as pool:
        while not Path("stop").exists():
            now = time.monotonic()
            if pending:
                active += now - previous
            previous = now
            if now - last > 1:
                last = now
                put(
                    root / (Path.cwd().name + ".json"),
                    dict(
                        time=time.time(),
                        active=active,
                        queued=len(pending),
                        admitted=counts,
                        serializing=len(saves),
                    ),
                )
                while len(pending) < 192 and len(saves) < 64:
                    files = sorted(queue.glob("*.json"))
                    if not files:
                        break
                    path = files[0]
                    claim = root / "claimed" / path.name
                    try:
                        path.rename(claim)
                    except FileNotFoundError:
                        continue
                    admit(json.loads(claim.read_text()))
                    counts += 1
            while saves and (saves[0].done() or len(saves) > 128):
                saves.pop(0).result()
            if pending:
                for result in engine.step():
                    if result.finished:
                        saves.append(
                            pool.submit(save, result, pending.pop(result.request_id))
                        )
            else:
                time.sleep(0.08)
