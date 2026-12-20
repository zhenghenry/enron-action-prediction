"""Use the cached frozen judge on GPU 0 between selection and optimization."""

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

PORT = 18771
MODEL = "Qwen/Qwen3.6-27B"
REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
FOLDER = "/dev/shm/wide-frozen-judge"
ACTIVE = (
    os.environ.get("REQUIRE_HISTORY") == "1"
    and Path("data/paired-history/H200_JUDGE").exists()
) or (
    os.environ.get("PAIR_V4") != "1"
    and Path("data/paired-wide/H200_JUDGE").exists()
    and os.environ.get("PAIR_GRADED") == "1"
    and os.environ.get("SELECTOR_TOP_P") == "1.0"
)


def available():
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/v1/models", timeout=4
        ) as r:
            return any(x["id"] == MODEL for x in json.load(r)["data"])
    except (OSError, ValueError, KeyError):
        return False


def start(remote):
    remote(f"""set -e
mkdir -p {FOLDER}; cd {FOLDER}
if [ -f pid ] && ps -p "$(cat pid)" -o args= |grep -q 'vllm serve /dev/shm/enron-judge.*--port {PORT}';then exit 0;fi
test "$(head -1 /dev/shm/enron-judge/.cache/huggingface/download/config.json.metadata)" = {REVISION}
for f in /dev/shm/enron-judge/model-*.safetensors; do test "$(head -1 /dev/shm/enron-judge/.cache/huggingface/download/$(basename "$f").metadata)" = {REVISION}; done
for i in $(seq 1 60); do
  used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -lt 2048 ];then break;fi
  sleep 1
done
test "$used" -lt 2048
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
nohup /venv/main/bin/vllm serve /dev/shm/enron-judge --host 127.0.0.1 --port {PORT} --served-model-name {MODEL} --max-model-len 262144 --max-num-seqs 96 --max-num-batched-tokens 8192 --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --language-model-only --gpu-memory-utilization 0.85 --disable-flashinfer-autotune --enforce-eager --disable-log-requests >server.log 2>&1 </dev/null & echo $! >pid
""")


def stop(remote):
    remote(f"""set -e
cd {FOLDER} || exit 0
if [ -f pid ] && ps -p "$(cat pid)" -o args= |grep -q 'vllm serve /dev/shm/enron-judge.*--port {PORT}';then
  kill -TERM "$(cat pid)"
fi
for i in $(seq 1 120); do
 used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
 if [ "$used" -lt 2048 ];then exit 0;fi
 sleep 1
done
exit 1""")


def connect(ssh):
    if available():
        return None
    p = subprocess.Popen(
        ssh[:1]
        + [
            "-o",
            "ExitOnForwardFailure=yes",
            "-N",
            "-L",
            f"127.0.0.1:{PORT}:127.0.0.1:{PORT}",
        ]
        + ssh[1:],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        if available():
            return p
        if p.poll() is not None:
            break
        time.sleep(2)
    p.terminate()
    raise RuntimeError("Frozen judge failed to become ready")
