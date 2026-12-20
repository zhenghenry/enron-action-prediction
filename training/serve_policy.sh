#!/bin/bash
set -eu
cd /workspace/enron
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
exec vllm serve /dev/shm/enron-qwen --served-model-name Qwen/Qwen3.6-35B-A3B \
    --host 127.0.0.1 --port 18765 --max-model-len 262144 --max-num-seqs 160 \
    --max-logprobs 128 --reasoning-parser qwen3 --enforce-eager --language-model-only \
    --gpu-memory-utilization 0.89 --disable-flashinfer-autotune --disable-log-requests
