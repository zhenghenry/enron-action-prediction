#!/bin/bash
set -eu
cd /workspace/enron
export PATH=/venv/main/bin:$PATH
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
unset VLLM_API_KEY
exec /venv/main/bin/vllm serve "$PWD/weights" \
   --served-model-name Qwen/Qwen3.6-27B --host 127.0.0.1 --port 18767 \
   --max-model-len 262144 --max-num-seqs 96 --max-num-batched-tokens 8192 --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --enforce-eager --language-model-only \
   --gpu-memory-utilization 0.90 --disable-flashinfer-autotune --disable-log-requests
