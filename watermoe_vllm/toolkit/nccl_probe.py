"""Explicit, small NCCL collective check before loading a large model."""
from __future__ import annotations

from datetime import timedelta
import json
import os
import socket


def _worker(rank, count, address):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=address, rank=rank, world_size=count,
                            timeout=timedelta(seconds=120))
    try:
        for dtype in (torch.float32, torch.bfloat16):
            value = torch.full((128,), float(rank + 1), device=f"cuda:{rank}", dtype=dtype)
            dist.all_reduce(value)
            if not bool((value == count * (count + 1) / 2).all()):
                raise RuntimeError(f"NCCL all_reduce produced incorrect results for {dtype}")
        item = torch.tensor([rank], device=f"cuda:{rank}")
        gathered = [torch.empty_like(item) for _ in range(count)]
        dist.all_gather(gathered, item)
        if [int(v.item()) for v in gathered] != list(range(count)):
            raise RuntimeError("NCCL all_gather produced incorrect rank order")
        torch.cuda.synchronize()
        print(json.dumps({"rank": rank, "device": torch.cuda.get_device_name(rank),
                          "all_reduce_fp32_bf16": "passed", "all_gather": "passed"}), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    import torch
    import torch.multiprocessing as mp
    count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    if not torch.cuda.is_available() or torch.cuda.device_count() != count:
        raise RuntimeError("NCCL probe cannot see the entire assigned GPU group")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    mp.spawn(_worker, args=(count, f"tcp://127.0.0.1:{port}"), nprocs=count, join=True)


if __name__ == "__main__":
    main()
