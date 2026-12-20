"""Run the selector experiment from the local workstation, with both SSH forwards active."""

import json
from collections import deque
import time
import urllib.request
import os
import random
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from training.batch_score import evaluate, summarize
from training.track import PROJECT, gql, key
from training.times import spans, summary
from training.validate import validate

D = Path("data/dynamic-high").resolve()
BASE = "/workspace/enron/dynamic"
ENV = f"export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONPATH=/workspace/enron/check:{BASE}/training; "
SSH = shlex.split(os.environ["H200_SSH"])
SSH[1:1] = ["-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6"]


def remote(command, body=None):
    return subprocess.run(
        SSH + [command],
        input=body,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout


def runstep(step, tasks, cache, log, wb):
    spans.clear()
    prior_count = sum(
        sum(1 for _ in (D / f"step-{i:02d}" / "prompts.jsonl").open())
        for i in range(1, step)
    )
    start = time.monotonic()
    folder = D / f"step-{step:02d}"
    folder.mkdir(exist_ok=True)
    tmp = f"/dev/shm/enron-dynamic-{step:02d}"
    prev = f"{BASE}/step-{step - 1}.pt"

    def cmd(c, body=None):
        return remote(f"cd {tmp} && " + c, body)

    remote(f"mkdir -p {tmp}")

    def roll(keys):
        tag = keys[0]
        rows = [
            dict(id=k, prompt=tasks[k]["prompt"], count=len(tasks[k]["candidates"]))
            for k in keys
        ]
        request = f"in-{tag}.json"
        result = f"out-{tag}.json"
        # Never overwrite an in-flight generation.
        script = f"cat > pending; if ! test -f {result} && ! test -f {request}; then mv pending {request}; fi; until test -f {result}; do if test -f finished; then exit 4; fi; sleep 1; done; cat {result}"
        return json.loads(cmd(script, json.dumps(rows)))

    records = folder / "prompts.jsonl"
    rows = list(map(json.loads, records.open())) if records.exists() else []
    order = list(tasks)
    random.Random(1000 + step).shuffle(order)
    assert [r["id"] for r in rows] == order[: len(rows)]
    retained = sum(r["status"] == "retain" for r in rows)
    if retained < 256:
        if step > 1:
            cmd(f"cp {prev} previous.pt")
        cmd("rm -f stop ready finished in-*.json out-*.json")
        proc = subprocess.Popen(
            SSH
            + [
                f"cd {tmp} && ( {ENV} /venv/main/bin/python {BASE}/training/batch_rollout.py {step} > rollout.log 2>&1; code=$?; touch finished; exit $code )"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with (
                ThreadPoolExecutor(1) as gen,
                ThreadPoolExecutor(8) as pipeline,
                ThreadPoolExecutor(208) as workers,
                records.open("a") as sink,
            ):
                pos = len(rows)
                pending = deque()

                def score_chunk(request):
                    return list(evaluate(tasks, request.result(), cache, log, workers))

                while retained < 256:
                    room = 256 - retained - sum(n for n, _ in pending)
                    while len(pending) < 8 and room > 0 and pos < len(order):
                        keys = order[pos : pos + min(32, room)]
                        pos += len(keys)
                        room -= len(keys)
                        pending.append(
                            (
                                len(keys),
                                pipeline.submit(score_chunk, gen.submit(roll, keys)),
                            )
                        )
                    assert pending, "exhausted unique prompts"
                    rejected = []
                    _, current = pending.popleft()
                    for r in current.result():
                        rows.append(r)
                        print(json.dumps(r), file=sink, flush=True)
                        if r["status"] == "retain":
                            retained += 1
                        else:
                            rejected.append(r["id"] + ".pt")
                    if rejected:
                        cmd("rm -f " + " ".join(rejected))
                    metrics = summarize(rows)
                    print(step, metrics, flush=True)
                    wb.log(
                        {"progress/" + k.split("/")[-1]: v for k, v in metrics.items()}
                        | {
                            "progress/collecting_update": step,
                            "progress/prompts_seen": len(rows) + prior_count,
                            "train/optimizer_step": step - 1,
                        }
                    )
        finally:
            cmd("touch stop")
            proc.wait(timeout=300)
    groups = {r["id"]: r["scores"] for r in rows if r["status"] == "retain"}
    assert len(groups) == 256
    if not (folder / "metrics.json").exists():
        training_start = time.monotonic()
        cmd("cat > groups.json", json.dumps(groups))
        cmd(
            f"({ENV} /venv/main/bin/python {BASE}/training/batch_train.py > train.log 2>&1 && cp next.pt {BASE}/step-{step}.pt)"
        )
        stats = json.loads(cmd("cat metrics.json"))
        training = time.monotonic() - training_start
        stats.update(summarize(rows))
        busy = float(cmd("cat rollout-time.txt"))
        stats.update(summary(start, training, busy))
        stats["train/retained_prompts"] = len(groups)
        stats["train/draws_per_prompt"] = len(next(iter(groups.values())))
        stats["train/predictor_thinking"] = 1
        stats.update({"train/optimizer_step": step, "train/trajectories": 8192})
        ckpt = subprocess.check_output(SSH + [f"cat {BASE}/step-{step}.pt"])
        assert len(ckpt) > 100000
        (folder / "adapter.pt").write_bytes(ckpt)
        (folder / "metrics.json").write_text(json.dumps(stats))
        cmd("rm -f " + " ".join(k + ".pt" for k in groups))
    stats = json.loads((folder / "metrics.json").read_text())
    print("completed", step, stats, flush=True)
    wb.log(stats)
    (folder / "logged").touch()


def main():
    import wandb

    for port in (18765, 18767):
        for attempt in range(100):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/models", timeout=5
                ) as r:
                    assert json.load(r)["data"]
                    break
            except OSError:
                time.sleep(4)
        else:
            raise RuntimeError("Server unavailable")
    tasks = {x["id"]: x for x in json.loads((D / "tasks.json").read_text())}
    assert len(tasks) >= 256 and all(len(k) == 64 and k.isalnum() for k in tasks)
    path = D / "score-cache.jsonl"
    cache = (
        {(k, tuple(s)): v for k, s, v in map(json.loads, path.open())}
        if path.exists()
        else {}
    )
    valrows = {x["id"]: x for x in json.loads((D / "validation.json").read_text())}
    assert valrows and not set(tasks) & set(valrows)
    valpath = D / "val-cache.jsonl"
    valcache = (
        {(k, tuple(sel)): r for k, sel, r in map(json.loads, valpath.open())}
        if valpath.exists()
        else {}
    )
    entity = gql("query {viewer {entity}}")["viewer"]["entity"]
    assert (
        gql(
            "query($e:String!,$p:String!){project(name:$p,entityName:$e){access}}",
            e=entity,
            p=PROJECT,
        )["project"]["access"]
        == "PRIVATE"
    )
    os.environ["WANDB_API_KEY"] = key()
    settings = wandb.Settings(
        console="off",
        disable_code=True,
        disable_git=True,
        disable_job_creation=True,
        x_disable_meta=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
    )
    with (
        path.open("a") as f,
        wandb.init(
            entity=entity,
            project=PROJECT,
            id="glm-high-g256-n32-v1",
            name="glm-high-g256-n32-v1",
            resume="allow",
            dir=str(D),
            settings=settings,
            config=dict(
                validation_interval=5,
                validation_prompts=len(valrows),
                prompts=256,
                n=32,
                steps=20,
                filter="generator std > 0",
                tasks=len(tasks),
                adapter="PiSSA rank16 layer39 o_proj",
                optimizer="Muon",
                lr=0.001,
                router_replay="R3",
                topk_log_probs=128,
                grpo_std_norm=False,
                predictor_thinking=True,
                judge="frozen Qwen3.6-27B",
                generator="Qwen3.6-35B-A3B",
                predictor="frozen Qwen3.6-35B-A3B",
                effort="high",
            ),
        ) as wb,
    ):
        print(wb.url, flush=True)
        wb.define_metric("train/optimizer_step")
        wb.define_metric("progress/prompts_seen")
        wb.define_metric("progress/*", step_metric="progress/prompts_seen")
        for prefix in [
            "timing",
            "validation",
            "teacher",
            "predictor",
            "mismatch",
            "sampling",
            "difficulty",
            "ripo",
        ]:
            wb.define_metric(prefix + "/*", step_metric="train/optimizer_step")
        for step in range(1, 21):
            if not (D / f"step-{step:02d}" / "logged").exists():
                runstep(step, tasks, cache, f, wb)
            folder = D / f"step-{step:02d}"
            if step % 5 == 0 and not (folder / "validation-logged").exists():
                val = validate(step, folder, valrows, valcache, remote, BASE, ENV)
                wb.log(dict(val, **{"train/optimizer_step": step}))
                print("validation", val, flush=True)
                (folder / "validation-logged").touch()


if __name__ == "__main__":
    main()
