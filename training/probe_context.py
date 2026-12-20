"""Verify maximum length with a non-sensitive synthetic prefill on a local forwarded server."""

import json
import sys
import urllib.request


def probe(port):
    base = f"http://127.0.0.1:{port}/v1/"
    with urllib.request.urlopen(base + "models", timeout=30) as resp:
        model = json.load(resp)["data"][0]
    n = model["max_model_len"]
    assert n == 262144
    payload = {
        "model": model["id"],
        "prompt": [1000] * (n - 1),
        "max_tokens": 1,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "seed": 42,
    }
    req = urllib.request.Request(
        base + "completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        usage = json.load(resp)["usage"]
    assert usage["prompt_tokens"] == n - 1 and usage["completion_tokens"] == 1
    print(model["id"], usage)


if __name__ == "__main__":
    probe(int(sys.argv[1]))
