#!/bin/sh
set -eu
mkdir -p data
if [ ! -x data/llama-b13468/llama-server ]; then
  curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13468/llama-b13468-bin-macos-arm64.tar.gz -o data/llama.tar.gz
  tar -C data -xzf data/llama.tar.gz
fi
if [ ! -f data/qwen.gguf ]; then
  curl -fsSL --retry 2 'https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-IQ2_M.gguf' -o data/qwen.part
  mv data/qwen.part data/qwen.gguf
fi
echo '2be7ef1ed7e1af8b10d3829102cf9a6c2bd5ddb64d675b4ece23a60799403d43  data/qwen.gguf' | shasum -a 256 -c -
exec data/llama-b13468/llama-server -m data/qwen.gguf --host 127.0.0.1 --port 18835 -a Qwen3.6-35B-A3B-UD-IQ2_M -c 4096 -np 1 -b 256 -ub 128 --reasoning off --no-warmup -ngl 99
