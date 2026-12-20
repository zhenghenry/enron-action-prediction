#!/bin/bash
# Isolated overlay for the H200 image with Python 3.14, Torch 2.14 and CUDA 13.2.
set -euo pipefail
mkdir -p /workspace/enron/mcore
cd /workspace/enron/mcore
cat >env.sh <<'EOF'
export PYTHONPATH=/workspace/enron/mcore/lib CUDA_HOME=/usr/local/cuda PATH=/venv/main/bin:/usr/local/cuda/bin:$PATH CUDNN_PATH=/usr/local/lib/python3.14/dist-packages/nvidia/cudnn
export MAX_JOBS=10 NVTE_CUDA_ARCHS=90 TORCH_CUDA_ARCH_LIST=9.0 NVTE_FRAMEWORK=pytorch
export NVIDIA_LIB=/usr/local/lib/python3.14/dist-packages/nvidia
export CPATH=$NVIDIA_LIB/cu13/include:$NVIDIA_LIB/nccl/include:$CUDNN_PATH/include:$CUDA_HOME/include/cccl
export LIBRARY_PATH=$NVIDIA_LIB/cu13/lib:$NVIDIA_LIB/nccl/lib:$CUDNN_PATH/lib
export LD_LIBRARY_PATH=$LIBRARY_PATH:${LD_LIBRARY_PATH:-}
EOF
. ./env.sh
install_mcore_overlay() {
  uv pip install --python /venv/main/bin/python --target lib --no-deps --no-cache --no-build-isolation "$@"
}
install_mcore_overlay pybind11 wheel megatron-bridge==0.8.0
install_mcore_overlay megatron-core==0.21.0
install_mcore_overlay transformer-engine-cu13==2.22.0 transformer-engine==2.22.0 nvidia-cudnn-frontend nvdlfw-inspect onnxscript onnx onnx_ir ml_dtypes
install_mcore_overlay transformer-engine-torch==2.22.0
install_mcore_overlay flash-linear-attention==0.6.0 fla-core==0.6.0 omegaconf hydra-core peft datasets diffusers qwen-vl-utils tensorboard nvidia-resiliency-ext
install_mcore_overlay antlr4-python3-runtime==4.13.2 dill xxhash multiprocess pyarrow tensorboard-data-server markdown pandas python-dateutil six pytz tzdata aiohttp fsspec scipy
python -c 'from megatron.bridge import AutoBridge'
