#!/bin/bash
set -eu
cd /workspace/enron
export PATH=/venv/main/bin:$PATH
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
unset VLLM_API_KEY
exec /venv/main/bin/vllm serve "$PWD/weights" \
   --served-model-name Qwen/Qwen3.6-27B --host 127.0.0.1 --port 18767 \
   --max-model-len 262144 --max-num-seqs 24 --max-num-batched-tokens 2048 --disable-prefix-caching --enforce-eager --language-model-only \
   --gpu-memory-utilization 0.975 --disable-flashinfer-autotune --disable-log-requests
