"""Benchmark identical archived treatment predictions with no optimizer side effects."""

import json, time, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from training.joint import remote, RUBRIC, D
from training.paired import request
from training.reward_version import score
from training.status_rule import instructions
from signal_pilot import judge


def metrics():
    data = (
        urllib.request.urlopen("http://127.0.0.1:18767/metrics", timeout=5)
        .read()
        .decode()
        .splitlines()
    )
    return [
        sum(
            float(l.split()[-1])
            for l in data
            if l.startswith("vllm:" + key + "_total{")
        )
        for key in [
            "prefix_cache_hits",
            "prefix_cache_queries",
            "generation_tokens",
            "prompt_tokens",
        ]
    ]


def main():
    path = Path("data/paired-v4/step-21")
    rows = [
        r
        for r in map(json.loads, (path / "rows.jsonl").open())
        if r["context"] and all(v is not None for v in r["rewards"])
    ][:6]
    tasks = {t["id"]: t for t in json.load(open("data/dynamic-high/tasks.json"))}
    data = json.loads(
        remote(
            """cd /dev/shm/lift-v4-21/stream/results && python3 -c 'import json,sys;print(json.dumps([json.load(open(k+"-"+str(i)+".json"))["actions"] for k in json.load(sys.stdin) for i in range(32)]))'""",
            json.dumps([r["id"] for r in rows]),
        )
    )
    jobs = []
    for r in rows:
        task = tasks[r["id"]]
        for y in r["rewards"]:
            a = data.pop(0)
            if a:
                jobs.append(
                    (
                        json.loads(request(task, r["context"])[1]["content"]),
                        task["reply"],
                        a,
                        y,
                    )
                )

    def run(job):
        c, reply, a, y = job
        try:
            v, _ = judge(c, reply, a, rubric=instructions(RUBRIC, a), compact=compact)
            return score(v), "reason" in v
        except ValueError:
            return None, False

    for spec in sys.argv[1:]:
        compact = spec.endswith("s")
        n = int(spec[:-1])
        before = metrics()
        start = time.monotonic()
        with ThreadPoolExecutor(n) as pool:
            out = list(pool.map(run, jobs))
        seconds = time.monotonic() - start
        hits, queries, generated, prompt = [b - a for a, b in zip(before, metrics())]
        result = dict(
            spec=spec,
            n=len(out),
            elapsed=seconds,
            rate=len(out) / seconds,
            full=sum(x[1] for x in out),
            same=sum(x[0] == r[-1] for x, r in zip(out, jobs)),
            invalid=sum(x[0] == None for x in out),
            prefix_hit=hits / max(1, queries),
            tokens=generated / len(out),
        )
        print(result, flush=True)
        with (D / "benchmark.jsonl").open("a") as sink:
            print(json.dumps(result), file=sink)


if __name__ == "__main__":
    main()
