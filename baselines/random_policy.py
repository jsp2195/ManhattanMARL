from __future__ import annotations

from typing import Dict, List

import numpy as np

from traffic_env import ManhattanTrafficEnv


class RandomPolicy:
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, env: ManhattanTrafficEnv, vehicle_ids: List[int]) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for vid in vehicle_ids:
            node = int(env.vehicle_node[vid].item())
            choices = env.graph_data.node_to_out_edges[node]
            if choices:
                out[vid] = int(choices[self.rng.integers(0, len(choices))])
        return out
