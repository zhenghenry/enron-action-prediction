#!/bin/sh
set -eu
mkdir -p data/models
fetch() {
 if [ ! -s "$2" ]; then
   curl -fsSL --retry 2 "https://huggingface.co/$1" -o "$2.part"
   mv "$2.part" "$2"
 fi
}
fetch Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf data/models/q25.gguf
if [ ! -x data/llama-b13468/llama-server ]; then
 curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13468/llama-b13468-bin-macos-arm64.tar.gz -o data/llama.tar.gz
 tar -C data -xzf data/llama.tar.gz
fi
echo $$ > data/annotator.pid
exec data/llama-b13468/llama-server -m data/models/q25.gguf -a curator -c 8192 -np 8 -b 1024 -ub 512 --host 127.0.0.1 --port 18839 -ngl 99 --no-webui
