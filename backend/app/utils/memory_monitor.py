"""System and process memory monitoring utilities."""

import os
import gc
import psutil
import torch


def get_memory_snapshot() -> dict:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    rss_bytes = proc.memory_info().rss
    cuda_info = None
    if torch.cuda.is_available():
        cuda_info = {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
        }
    return {
        "system_total_gb": round(vm.total / 1e9, 2),
        "system_available_gb": round(vm.available / 1e9, 2),
        "system_used_percent": round(vm.percent, 1),
        "process_rss_gb": round(rss_bytes / 1e9, 3),
        "process_rss_mb": round(rss_bytes / 1e6, 1),
        "cuda": cuda_info,
    }


def free_torch_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
