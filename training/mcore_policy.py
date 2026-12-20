"""Megatron Core model loaded directly from the local Qwen3.6 checkpoint."""

import os
from pathlib import Path
import torch
import torch.distributed as dist
from megatron.core import parallel_state, tensor_parallel
from megatron.bridge import AutoBridge
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction


def load():
    torch.cuda.set_device(0)
    init = (Path.cwd() / ("dist-init-" + os.getenv("REPLICA", "solo"))).resolve()
    init.unlink(missing_ok=True)
    dist.init_process_group(
        "nccl",
        init_method=init.as_uri(),
        rank=0,
        world_size=1,
        device_id=torch.device("cuda:0"),
    )
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(42)
    bridge = AutoBridge.from_hf_pretrained(
        "/dev/shm/enron-qwen", trust_remote_code=False
    )
    p = bridge.to_megatron_provider(load_weights=True)
    print("provider", type(p), flush=True)
    p.tensor_model_parallel_size = 1
    p.pipeline_model_parallel_size = 1
    p.expert_model_parallel_size = 1
    p.context_parallel_size = 1
    p.sequence_parallel = False
    p.params_dtype = torch.bfloat16
    p.bf16 = True
    p.fp16 = False
    p.moe_enable_routing_replay = True
    p.moe_router_fusion = False
    p.moe_router_load_balancing_type = "none"
    p.recompute_granularity = None
    p.cpu_offloading = False
    p.mtp_num_layers = None
    p.gradient_accumulation_fusion = False
    p.finalize()
    model = p.provide_distributed_model(wrap_with_ddp=False)[0]
    while hasattr(model, "module"):
        model = model.module
    model.eval().requires_grad_(False)
    core = model.language_model
    print(
        "model",
        type(core),
        "routers",
        len(RouterReplay.get_instances()),
        "peak",
        torch.cuda.max_memory_allocated() / 2**30,
        flush=True,
    )
    print(
        [
            (k, tuple(v.shape))
            for k, v in core.named_parameters()
            if k.endswith("linear_proj.weight")
        ][-3:],
        flush=True,
    )
    assert len(RouterReplay.get_instances()) == 40
    return core


if __name__ == "__main__":
    core = load()
    dist.destroy_process_group()
