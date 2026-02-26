from __future__ import annotations

from typing import Dict, List

import torch

from traffic_env import ManhattanTrafficEnv


class GreedyQueuePolicy:
    def select_action(self, env: ManhattanTrafficEnv, vehicle_ids: List[int]) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for vid in vehicle_ids:
            node = int(env.vehicle_node[vid].item())
            choices = env.graph_data.node_to_out_edges[node]
            if not choices:
                continue
            c = torch.tensor(choices, dtype=torch.long, device=env.device)
            best_idx = int(torch.argmin(env.edge_queues[c]).item())
            out[vid] = choices[best_idx]
        return out
