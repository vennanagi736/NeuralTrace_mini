"""
Generation performance and memory metrics calculation.
"""

from typing import Dict, Any, Optional


def compute_generation_metrics(
    input_token_count: int,
    output_token_count: int,
    ttft_ms: float,
    total_time_ms: float,
    mem_before: Dict[str, Any],
    mem_after: Dict[str, Any],
    stop_reason: str = "completed",
) -> Dict[str, Any]:
    total_sec = max(total_time_ms / 1000.0, 1e-6)
    tps = output_token_count / total_sec if output_token_count > 0 else 0.0
    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_time_ms": round(total_time_ms, 2),
        "total_time_s": round(total_sec, 3),
        "input_token_count": int(input_token_count),
        "output_token_count": int(output_token_count),
        "tokens_per_second": round(tps, 2),
        "process_rss_gb": mem_after.get("process_rss_gb"),
        "process_rss_delta_mb": round(
            (mem_after.get("process_rss_mb", 0.0) - mem_before.get("process_rss_mb", 0.0)), 2
        ),
        "system_available_gb": mem_after.get("system_available_gb"),
        "stop_reason": stop_reason,
    }
