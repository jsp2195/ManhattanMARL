from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List

import torch

from synthetic_demand import SyntheticDemandGenerator
from utils.graph_utils import GraphData


@dataclass
class StepOutput:
    obs_dict: Dict[int, torch.Tensor]
    reward_dict: Dict[int, float]
    done: bool
    info: Dict[str, Any]


class ManhattanTrafficEnv:
    def __init__(self, graph_data: GraphData, config: dict, device: torch.device) -> None:
        self.graph_data = graph_data
        self.config = config
        self.device = device

        self.max_vehicles = int(config["max_vehicles"])
        self.max_steps = int(config.get("max_steps", 1000))
        self.alpha = float(config.get("alpha", 0.15))
        self.beta = float(config.get("beta", 4.0))
        self.step_duration = float(config.get("step_duration", 1.0))
        self.cooperative_reward = bool(config.get("cooperative_reward", False))

        self.E = graph_data.num_edges
        self.N = graph_data.num_nodes

        self.edge_capacity = graph_data.edge_capacity.to(device)
        self.edge_free_time = graph_data.edge_free_time.to(device)
        self.edge_to_target = graph_data.edge_to_target_node.to(device)

        self.edge_queues = torch.zeros(self.E, dtype=torch.float32, device=device)
        self.vehicle_edge = torch.full((self.max_vehicles,), -1, dtype=torch.long, device=device)
        self.vehicle_node = torch.full((self.max_vehicles,), -1, dtype=torch.long, device=device)
        self.vehicle_remaining_time = torch.zeros(self.max_vehicles, dtype=torch.float32, device=device)
        self.vehicle_destination = torch.full((self.max_vehicles,), -1, dtype=torch.long, device=device)
        self.vehicle_active_mask = torch.zeros(self.max_vehicles, dtype=torch.bool, device=device)
        self.vehicle_start_time = torch.zeros(self.max_vehicles, dtype=torch.long, device=device)
        self.completed_mask = torch.zeros(self.max_vehicles, dtype=torch.bool, device=device)

        self.time_step = 0
        self.total_completed = 0
        self.travel_times: List[float] = []

        demand_cfg = config["demand"]
        self.demand_generator = SyntheticDemandGenerator(
            graph_data=graph_data,
            arrival_rate=float(demand_cfg["arrival_rate"]),
            rush_hour_schedule=demand_cfg.get("rush_hour_schedule", []),
            seed=int(config.get("seed", 42)),
        )

    def reset(self) -> Dict[int, torch.Tensor]:
        self.edge_queues.zero_()
        self.vehicle_edge.fill_(-1)
        self.vehicle_node.fill_(-1)
        self.vehicle_remaining_time.zero_()
        self.vehicle_destination.fill_(-1)
        self.vehicle_active_mask.zero_()
        self.vehicle_start_time.zero_()
        self.completed_mask.zero_()

        self.time_step = 0
        self.total_completed = 0
        self.travel_times = []

        self._spawn_vehicles()
        return self._build_obs_dict(self._decision_vehicle_ids())

    def _spawn_vehicles(self) -> None:
        arrivals = self.demand_generator.generate(self.time_step)
        if not arrivals:
            return
        free_slots = torch.where(~self.vehicle_active_mask & ~self.completed_mask)[0]
        if free_slots.numel() == 0:
            return
        take = min(len(arrivals), int(free_slots.numel()))
        slots = free_slots[:take]
        arr = arrivals[:take]
        origins = torch.tensor([a[0] for a in arr], dtype=torch.long, device=self.device)
        dests = torch.tensor([a[1] for a in arr], dtype=torch.long, device=self.device)

        self.vehicle_active_mask[slots] = True
        self.vehicle_node[slots] = origins
        self.vehicle_destination[slots] = dests
        self.vehicle_edge[slots] = -1
        self.vehicle_remaining_time[slots] = 0.0
        self.vehicle_start_time[slots] = self.time_step

    def _edge_travel_times(self) -> torch.Tensor:
        ratio = torch.clamp(self.edge_queues / torch.clamp(self.edge_capacity, min=1.0), min=0.0)
        return self.edge_free_time * (1.0 + self.alpha * torch.pow(ratio, self.beta))

    def _decision_vehicle_ids(self) -> torch.Tensor:
        return torch.where(self.vehicle_active_mask & (self.vehicle_edge < 0))[0]

    def _advance_vehicles(self) -> None:
        moving = self.vehicle_active_mask & (self.vehicle_edge >= 0)
        if not torch.any(moving):
            return
        self.vehicle_remaining_time[moving] -= self.step_duration
        arrived = moving & (self.vehicle_remaining_time <= 0)
        if not torch.any(arrived):
            return

        arrived_ids = torch.where(arrived)[0]
        edges = self.vehicle_edge[arrived_ids]
        self.edge_queues.index_add_(0, edges, -torch.ones_like(edges, dtype=torch.float32))
        self.edge_queues.clamp_(min=0.0)

        target_nodes = self.edge_to_target[edges]
        self.vehicle_node[arrived_ids] = target_nodes
        self.vehicle_edge[arrived_ids] = -1

        reached_destination = target_nodes == self.vehicle_destination[arrived_ids]
        if torch.any(reached_destination):
            done_ids = arrived_ids[reached_destination]
            self.vehicle_active_mask[done_ids] = False
            self.completed_mask[done_ids] = True
            travel_time = (self.time_step - self.vehicle_start_time[done_ids]).float()
            self.travel_times.extend(travel_time.cpu().tolist())
            self.total_completed += int(done_ids.numel())

    def _apply_actions(self, action_dict: Dict[int, int]) -> None:
        if not action_dict:
            return
        travel_times = self._edge_travel_times()
        ids = torch.tensor(list(action_dict.keys()), dtype=torch.long, device=self.device)
        edges = torch.tensor(list(action_dict.values()), dtype=torch.long, device=self.device)

        valid = self.vehicle_active_mask[ids] & (self.vehicle_edge[ids] < 0)
        ids = ids[valid]
        edges = edges[valid]
        if ids.numel() == 0:
            return

        current_nodes = self.vehicle_node[ids]
        src_of_edge = self.graph_data.edge_to_source_node.to(self.device)[edges]
        node_match = src_of_edge == current_nodes

        ids = ids[node_match]
        edges = edges[node_match]
        if ids.numel() == 0:
            return

        self.vehicle_edge[ids] = edges
        self.vehicle_node[ids] = -1
        self.vehicle_remaining_time[ids] = travel_times[edges]
        self.edge_queues.index_add_(0, edges, torch.ones_like(edges, dtype=torch.float32))

    def _obs_for_vehicle(self, vid: int) -> torch.Tensor:
        max_out = self.graph_data.max_out_degree
        node = int(self.vehicle_node[vid].item())
        if node < 0:
            return torch.zeros(max_out * 3 + 3, dtype=torch.float32, device=self.device)

        out_edges = self.graph_data.node_to_out_edges[node]
        tt = self._edge_travel_times()

        q = torch.zeros(max_out, dtype=torch.float32, device=self.device)
        t = torch.zeros(max_out, dtype=torch.float32, device=self.device)
        d = torch.zeros(max_out, dtype=torch.float32, device=self.device)

        if out_edges:
            eidx = torch.tensor(out_edges[:max_out], dtype=torch.long, device=self.device)
            m = eidx.numel()
            q[:m] = self.edge_queues[eidx]
            t[:m] = tt[eidx]
            dst = self.edge_to_target[eidx].cpu()
            goal = int(self.vehicle_destination[vid].item())
            dvals = self.graph_data.free_flow_dist[dst, goal]
            d[:m] = dvals.to(self.device)

        local_cong = q.mean() if len(out_edges) > 0 else torch.tensor(0.0, device=self.device)
        global_cong = torch.mean(self.edge_queues / torch.clamp(self.edge_capacity, min=1.0))
        time_frac = torch.tensor(self.time_step / max(self.max_steps, 1), dtype=torch.float32, device=self.device)
        return torch.cat([q, t, d, torch.stack([local_cong, global_cong, time_frac])], dim=0)

    def _build_obs_dict(self, vids: torch.Tensor) -> Dict[int, torch.Tensor]:
        return {int(v.item()): self._obs_for_vehicle(int(v.item())) for v in vids}

    def step(self, action_dict: Dict[int, int]) -> tuple[Dict[int, torch.Tensor], Dict[int, float], bool, Dict[str, Any]]:
        self._apply_actions(action_dict)
        self._advance_vehicles()
        self.time_step += 1
        self._spawn_vehicles()

        decision_ids = self._decision_vehicle_ids()
        obs_dict = self._build_obs_dict(decision_ids)

        rewards: Dict[int, float] = {}
        tt = self._edge_travel_times()
        for vid in decision_ids.tolist():
            node = int(self.vehicle_node[vid].item())
            goal = int(self.vehicle_destination[vid].item())
            est = float(self.graph_data.free_flow_dist[node, goal].item())
            base_reward = -0.01 * est
            if self.cooperative_reward:
                base_reward -= float(tt.mean().item()) * 0.001
            rewards[vid] = base_reward

        done = self.time_step >= self.max_steps
        info = {
            "time_step": self.time_step,
            "active_vehicles": int(self.vehicle_active_mask.sum().item()),
            "completed": self.total_completed,
            "mean_queue": float(self.edge_queues.mean().item()),
        }
        return obs_dict, rewards, done, info
