"""Collect counters locally over loopback. No prompts or API keys."""

import json
import os
import shlex
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from training.diagnose import report

root = Path("data/dynamic-high")


def sample(job):
    role, port, cmd = job
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=8) as r:
        raw = r.read().decode()

    def counter(name):
        return sum(
            float(x.split()[-1])
            for x in raw.splitlines()
            if x.startswith("vllm:" + name + "{")
        )

    result = {
        name: counter(name)
        for name in (
            "num_requests_running",
            "num_requests_waiting",
            "kv_cache_usage_perc",
            "num_preemptions_total",
            "request_success_total",
            "generation_tokens_total",
            "prompt_tokens_total",
        )
    }
    result["time"] = time.time()
    gpu = subprocess.check_output(
        shlex.split(cmd)
        + [
            "nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits"
        ],
        text=True,
        timeout=15,
        stderr=subprocess.DEVNULL,
    )
    result["gpus"] = [list(map(float, x.split(","))) for x in gpu.strip().splitlines()]
    return result


def main():
    jobs = [
        ("predictor", 18765, os.environ["H200_SSH"]),
        ("judge", 18767, os.environ["RTX_SSH"]),
    ]
    previous = {}
    with ThreadPoolExecutor(2) as pool, (root / "serving.jsonl").open("a") as f:
        while True:
            todo = {job[0]: pool.submit(sample, job) for job in jobs}
            for role, future in todo.items():
                try:
                    m = future.result()
                except (OSError, ValueError, subprocess.SubprocessError):
                    continue
                if role in previous:
                    for name in (
                        "generation_tokens_total",
                        "prompt_tokens_total",
                        "request_success_total",
                    ):
                        m[name + "_per_s"] = (m[name] - previous[role][name]) / (
                            m["time"] - previous[role]["time"]
                        )
                previous[role] = m
                print(json.dumps(dict(role=role, **m)), file=f, flush=True)
            data = report(root)
            (root / "diagnostics.json").write_text(json.dumps(data, indent=2))
            if data["completed_steps"] == 20:
                break
            try:
                os.kill(int(os.environ["RUN_PID"]), 0)
            except ProcessLookupError:
                break
            time.sleep(12)


if __name__ == "__main__":
    main()
