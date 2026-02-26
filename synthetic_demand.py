from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from utils.graph_utils import GraphData


@dataclass
class SyntheticDemandGenerator:
    graph_data: GraphData
    base_arrival_rate: float
    max_arrival_rate: float
    rush_hour_schedule: list
    seed: int

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        boundary = np.where(self.graph_data.boundary_mask.numpy())[0]
        self.origin_candidates = boundary if boundary.size > 0 else np.arange(self.graph_data.num_nodes)
        self.dest_candidates = np.arange(self.graph_data.num_nodes)
        self.episode_idx = 0

    def set_episode(self, episode_idx: int) -> None:
        self.episode_idx = max(int(episode_idx), 0)

    def ramp_schedule(self, episode: int) -> float:
        ramp_len = 200
        frac = min(max(float(episode) / ramp_len, 0.0), 1.0)
        return self.base_arrival_rate + frac * (self.max_arrival_rate - self.base_arrival_rate)

    def _current_rate(self, time_step: int) -> float:
        rate = self.ramp_schedule(self.episode_idx)
        for item in self.rush_hour_schedule:
            start = int(item.get("start", 0))
            end = int(item.get("end", 0))
            factor = float(item.get("factor", 1.0))
            if start <= time_step <= end:
                rate *= factor
        return max(rate, 0.0)

    def generate(self, time_step: int) -> List[Tuple[int, int]]:
        lam = self._current_rate(time_step)
        num = int(self.rng.poisson(lam=lam))
        if num <= 0:
            return []

        origins = self.rng.choice(self.origin_candidates, size=num, replace=True)
        destinations = self.rng.choice(self.dest_candidates, size=num, replace=True)
        same = origins == destinations
        while np.any(same):
            destinations[same] = self.rng.choice(self.dest_candidates, size=int(np.sum(same)), replace=True)
            same = origins == destinations
        return list(zip(origins.tolist(), destinations.tolist()))
