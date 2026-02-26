from __future__ import annotations

from typing import Dict, List

from traffic_env import ManhattanTrafficEnv


class ShortestPathPolicy:
    def __init__(self, env: ManhattanTrafficEnv) -> None:
        self.env = env

    def select_action(self, env: ManhattanTrafficEnv, vehicle_ids: List[int]) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for vid in vehicle_ids:
            node = int(env.vehicle_node[vid].item())
            goal = int(env.vehicle_destination[vid].item())
            edge = int(env.graph_data.free_flow_next_hop[node, goal].item())
            if edge >= 0:
                out[vid] = edge
        return out
