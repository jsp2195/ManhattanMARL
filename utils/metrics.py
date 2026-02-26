from __future__ import annotations

import torch


def average_travel_time(travel_times: torch.Tensor) -> float:
    if travel_times.numel() == 0:
        return 0.0
    return float(travel_times.mean().item())


def total_delay(actual: torch.Tensor, free_flow: torch.Tensor) -> float:
    if actual.numel() == 0:
        return 0.0
    return float(torch.clamp(actual - free_flow, min=0.0).sum().item())


def throughput(completed_count: int, episode_length: int) -> float:
    if episode_length <= 0:
        return 0.0
    return float(completed_count) / float(episode_length)


def congestion_ratio(edge_queues: torch.Tensor, edge_capacity: torch.Tensor) -> float:
    ratio = edge_queues / torch.clamp(edge_capacity, min=1.0)
    return float(ratio.mean().item())
