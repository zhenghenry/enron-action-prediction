"""Portable H200 client. Uses a local OpenAI-compatible server, no data upload."""

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load(p):
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def request_json(port, endpoint, **payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as f:
        return json.load(f)


NATIVE_CONTEXT = 262144
OUTPUT_BUDGET = 32768


def sampling(role):
    if role not in {"predictor", "generator", "judge"}:
        raise ValueError("unknown model role")
    thinking = role == "predictor"
    return {
        "temperature": 1.0 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "seed": 42,
    }


def infer(row, model, port):
    r = request_json(
        port,
        "v1/chat/completions",
        model=model,
        messages=row["messages"],
        max_tokens=OUTPUT_BUDGET,
        **sampling("predictor"),
        response_format={"type": "json_object"},
    )
    choice = r["choices"][0]
    msg = choice["message"]
    if not msg.get("reasoning") and not msg.get("reasoning_content"):
        raise ValueError("Expected a thinking response from the qwen3 reasoning parser")
    raw = msg.get("content") or ""
    if "<think>" in raw or "</think>" in raw:
        raise ValueError("Unparsed reasoning")
    r["usage"]["thinking_enabled"] = True
    r["usage"]["budget_reached"] = choice["finish_reason"] == "length"
    try:
        actions = json.loads(raw)["actions"]
        vocab = set(
            row["messages"][0]["content"].split("Allowed types: ")[1].split(", ")
        )
        if (
            not isinstance(actions, list)
            or not actions
            or any(
                a["type"] not in vocab or not isinstance(a["details"], str)
                for a in actions
            )
        ):
            raise ValueError("invalid action")
        if choice["finish_reason"] != "stop":
            raise ValueError("truncated")
    except (TypeError, ValueError, KeyError):
        actions = None
    return {
        "id": row["id"],
        "model": model,
        "actions": actions,
        "raw": raw,
        "usage": r.get("usage"),
    }


def predict(args):
    root = Path(args.data)
    modes = args.modes.split(",")
    if not modes or any(
        m not in ("baseline", "history", "random", "recent", "bm25", "teacher")
        for m in modes
    ):
        raise ValueError("unknown mode")
    inputs = {m: load(root / (m + ".jsonl")) for m in modes}
    order = [x["id"] for x in inputs[modes[0]]]
    if any([x["id"] for x in rs] != order for rs in inputs.values()):
        raise ValueError("unaligned files")
    if args.limit:
        order = order[: args.limit]
    if args.dry_run:
        print(len(order), "examples across", modes)
        return
    with ThreadPoolExecutor(args.workers) as pool:
        for mode, rows in inputs.items():
            run = hashlib.sha256(
                ("native-qwen-v2" + args.model + json.dumps(rows)).encode()
            ).hexdigest()[:12]
            path = root / f"predictions-{mode}-{run}.jsonl"
            done = {r["id"] for r in load(path)} if path.exists() else set()
            jobs = [r for r in rows[: len(order)] if r["id"] not in done]
            with path.open("a") as f:
                for r in pool.map(lambda x: infer(x, args.model, args.port), jobs):
                    f.write(json.dumps(r) + "\n")
                    f.flush()
            print(mode, path)


def score(files, ref_path):
    ref = {
        x["id"]: set(x["actions"])
        for x in load(ref_path)
        if x.get("verified") is True and x["actions"]
    }
    if not ref:
        raise ValueError(
            "No human-verified action sets. Review the sample before scoring."
        )
    predictions = [{r["id"]: r for r in load(p)} for p in files]
    if any(set(p) != set(predictions[0]) for p in predictions):
        raise ValueError("Prediction IDs differ between conditions")
    ids = ref.keys() & predictions[0].keys()
    if not ids:
        raise ValueError("No verified labels for these examples")
    results = []
    for p in predictions:
        results.append(
            {k: {a["type"] for a in p[k]["actions"] or []} == ref[k] for k in ids}
        )
    for path, result in zip(files, results):
        print(
            path,
            len(ids),
            "verified",
            sum(result.values()) / len(ids),
            "exact action set accuracy",
            sum(result[k] and not results[0][k] for k in ids),
            "fixes",
            sum(not result[k] and results[0][k] for k in ids),
            "regressions vs first file",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    p.add_argument("--modes", default="baseline,history")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--score", nargs="+", type=Path)
    p.add_argument("--verified", type=Path)
    a = p.parse_args()
    if a.score:
        if not a.verified:
            p.error("Supply --verified with a reviewed reference file")
        score(a.score, a.verified)
    else:
        predict(a)
