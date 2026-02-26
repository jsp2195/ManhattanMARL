from __future__ import annotations

from typing import Dict

import torch


def mean_travel_time(travel_times: torch.Tensor) -> Dict[str, float]:
    value = float(travel_times.mean().item()) if travel_times.numel() > 0 else 0.0
    return {"mean_travel_time": value}


def total_system_delay(travel_times: torch.Tensor, free_flow_times: torch.Tensor) -> Dict[str, float]:
    if travel_times.numel() == 0:
        return {"total_system_delay": 0.0}
    delay = torch.clamp(travel_times - free_flow_times, min=0.0)
    return {"total_system_delay": float(delay.sum().item())}


def throughput(completed_count: int) -> Dict[str, float]:
    return {"throughput": float(completed_count)}


def congestion_ratio(edge_queues: torch.Tensor, capacity: torch.Tensor) -> Dict[str, float]:
    cap = torch.clamp(capacity, min=1.0)
    ratio = edge_queues / cap
    return {"congestion_ratio": float(ratio.mean().item())}
