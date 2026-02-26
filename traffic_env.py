from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from synthetic_demand import SyntheticDemandGenerator
from utils.graph_utils import GraphData


class ManhattanTrafficEnv:
    def __init__(self, graph_data: GraphData, config: dict, device: torch.device) -> None:
        self.graph_data = graph_data
        self.config = config
        self.device = device

        self.max_vehicles = int(config["max_vehicles"])
        self.max_steps = int(config.get("max_steps", 1000))
        self.step_duration = float(config.get("step_duration", 1.0))
        self.alpha = float(config.get("alpha", 0.15))
        self.beta = float(config.get("beta", 4.0))
        self.completion_bonus = float(config.get("completion_bonus", 100.0))
        self.congestion_penalty_weight = float(config.get("congestion_penalty_weight", 0.0))

        self.E = graph_data.num_edges
        self.V = graph_data.num_nodes
        self.max_out = graph_data.max_out_degree

        self.edge_capacity = graph_data.edge_capacity.to(device)
        self.edge_free_time = graph_data.edge_free_time.to(device)
        self.edge_source = graph_data.edge_to_source_node.to(device)
        self.edge_target = graph_data.edge_to_target_node.to(device)
        self.total_capacity = float(torch.clamp(self.edge_capacity, min=1.0).sum().item())

        self.out_edges_padded = graph_data.out_edges_padded.to(device)
        self.out_edges_mask = graph_data.out_edges_mask.to(device)

        # edge_queues: [E]
        self.edge_queues = torch.zeros(self.E, dtype=torch.float32, device=device)
        # vehicle tensors: [N_max]
        self.vehicle_active = torch.zeros(self.max_vehicles, dtype=torch.bool, device=device)
        self.vehicle_edge = torch.full((self.max_vehicles,), -1, dtype=torch.long, device=device)
        self.vehicle_node = torch.full((self.max_vehicles,), -1, dtype=torch.long, device=device)
        self.vehicle_remaining = torch.zeros(self.max_vehicles, dtype=torch.float32, device=device)
        self.vehicle_destination = torch.full((self.max_vehicles,), -1, dtype=torch.long, device=device)
        self.vehicle_start_step = torch.zeros(self.max_vehicles, dtype=torch.long, device=device)
        self.vehicle_free_flow_elapsed = torch.zeros(self.max_vehicles, dtype=torch.float32, device=device)
        self.vehicle_travel_time = torch.zeros(self.max_vehicles, dtype=torch.float32, device=device)

        self.time_step = 0
        self.episode_idx = 0
        self.completed_count = 0
        self.completed_travel_times: List[float] = []
        self.completed_free_flow_times: List[float] = []

        demand_cfg = config["demand"]
        self.demand = SyntheticDemandGenerator(
            graph_data=graph_data,
            base_arrival_rate=float(demand_cfg["base_arrival_rate"]),
            max_arrival_rate=float(demand_cfg["max_arrival_rate"]),
            rush_hour_schedule=demand_cfg.get("rush_hour_schedule", []),
            seed=int(config.get("seed", 42)),
        )

    def _edge_travel_time(self) -> torch.Tensor:
        # returns [E]
        ratio = torch.clamp(self.edge_queues / torch.clamp(self.edge_capacity, min=1.0), min=0.0)
        return self.edge_free_time * (1.0 + self.alpha * torch.pow(ratio, self.beta))

    def reset(self, episode_idx: int = 0) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.BoolTensor]:
        self.edge_queues.zero_()
        self.vehicle_active.zero_()
        self.vehicle_edge.fill_(-1)
        self.vehicle_node.fill_(-1)
        self.vehicle_remaining.zero_()
        self.vehicle_destination.fill_(-1)
        self.vehicle_start_step.zero_()
        self.vehicle_free_flow_elapsed.zero_()
        self.vehicle_travel_time.zero_()

        self.time_step = 0
        self.episode_idx = int(episode_idx)
        self.completed_count = 0
        self.completed_travel_times = []
        self.completed_free_flow_times = []

        self.demand.set_episode(self.episode_idx)
        self._spawn_vehicles()
        return self.get_active_observations()

    def _spawn_vehicles(self) -> None:
        arrivals = self.demand.generate(self.time_step)
        if not arrivals:
            return

        slots = torch.where(~self.vehicle_active)[0]
        if slots.numel() == 0:
            return
        n = min(len(arrivals), int(slots.numel()))
        selected = slots[:n]

        origins = torch.tensor([arrivals[i][0] for i in range(n)], dtype=torch.long, device=self.device)
        dests = torch.tensor([arrivals[i][1] for i in range(n)], dtype=torch.long, device=self.device)

        self.vehicle_active[selected] = True
        self.vehicle_edge[selected] = -1
        self.vehicle_node[selected] = origins
        self.vehicle_destination[selected] = dests
        self.vehicle_remaining[selected] = 0.0
        self.vehicle_start_step[selected] = self.time_step
        self.vehicle_free_flow_elapsed[selected] = 0.0
        self.vehicle_travel_time[selected] = 0.0

    def _apply_actions(self, action_dict: Dict[int, int]) -> Tuple[torch.LongTensor, torch.FloatTensor]:
        if not action_dict:
            return torch.empty(0, dtype=torch.long, device=self.device), torch.empty(0, dtype=torch.float32, device=self.device)

        vids = torch.tensor(list(action_dict.keys()), dtype=torch.long, device=self.device)
        edges = torch.tensor(list(action_dict.values()), dtype=torch.long, device=self.device)

        valid = self.vehicle_active[vids] & (self.vehicle_edge[vids] < 0)
        vids = vids[valid]
        edges = edges[valid]
        if vids.numel() == 0:
            return vids, torch.empty(0, dtype=torch.float32, device=self.device)

        src_match = self.edge_source[edges] == self.vehicle_node[vids]
        vids = vids[src_match]
        edges = edges[src_match]
        if vids.numel() == 0:
            return vids, torch.empty(0, dtype=torch.float32, device=self.device)

        edge_tt = self._edge_travel_time()
        is_full = self.edge_queues[edges] >= self.edge_capacity[edges]
        accepted = ~is_full

        acc_vids = vids[accepted]
        acc_edges = edges[accepted]
        rej_vids = vids[is_full]

        if acc_vids.numel() > 0:
            self.vehicle_edge[acc_vids] = acc_edges
            self.vehicle_node[acc_vids] = -1
            self.vehicle_remaining[acc_vids] = edge_tt[acc_edges]
            self.vehicle_free_flow_elapsed[acc_vids] += self.edge_free_time[acc_edges]
            self.edge_queues.index_add_(0, acc_edges, torch.ones_like(acc_edges, dtype=torch.float32))

        penalties = torch.zeros(vids.numel(), dtype=torch.float32, device=self.device)
        penalties[is_full] = -2.0
        return vids, penalties

    def _advance_vehicles(self) -> torch.LongTensor:
        moving = self.vehicle_active & (self.vehicle_edge >= 0)
        if not torch.any(moving):
            return torch.empty(0, dtype=torch.long, device=self.device)

        self.vehicle_remaining[moving] -= self.step_duration
        self.vehicle_travel_time[moving] += self.step_duration

        arrived = moving & (self.vehicle_remaining <= 0)
        if not torch.any(arrived):
            return torch.empty(0, dtype=torch.long, device=self.device)

        arrived_vids = torch.where(arrived)[0]
        arrived_edges = self.vehicle_edge[arrived_vids]

        # Spillback: limit exits per edge per step by edge capacity.
        order = torch.argsort(arrived_edges)
        sorted_vids = arrived_vids[order]
        sorted_edges = arrived_edges[order]

        edge_change = torch.ones_like(sorted_edges, dtype=torch.bool)
        edge_change[1:] = sorted_edges[1:] != sorted_edges[:-1]
        group_id = torch.cumsum(edge_change.to(torch.long), dim=0) - 1

        start_idx = torch.where(edge_change)[0]
        pos_in_group = torch.arange(sorted_edges.numel(), device=self.device) - start_idx[group_id]
        edge_cap_int = torch.clamp(self.edge_capacity[sorted_edges].floor().to(torch.long), min=1)
        can_exit = pos_in_group < edge_cap_int

        exit_vids = sorted_vids[can_exit]
        exit_edges = sorted_edges[can_exit]
        blocked_vids = sorted_vids[~can_exit]

        if exit_vids.numel() > 0:
            self.edge_queues.index_add_(0, exit_edges, -torch.ones_like(exit_edges, dtype=torch.float32))
            self.edge_queues.clamp_(min=0.0)
            targets = self.edge_target[exit_edges]
            self.vehicle_edge[exit_vids] = -1
            self.vehicle_node[exit_vids] = targets
            self.vehicle_remaining[exit_vids] = 0.0

        if blocked_vids.numel() > 0:
            self.vehicle_remaining[blocked_vids] = 1.0

        return exit_vids

    def _complete_vehicles(self, arrived_vids: torch.LongTensor) -> torch.LongTensor:
        if arrived_vids.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        reached = self.vehicle_node[arrived_vids] == self.vehicle_destination[arrived_vids]
        done_vids = arrived_vids[reached]
        if done_vids.numel() == 0:
            return done_vids

        self.vehicle_active[done_vids] = False
        travel = (self.time_step - self.vehicle_start_step[done_vids]).to(torch.float32)
        free_flow = self.vehicle_free_flow_elapsed[done_vids]

        self.completed_count += int(done_vids.numel())
        self.completed_travel_times.extend(travel.detach().cpu().tolist())
        self.completed_free_flow_times.extend(free_flow.detach().cpu().tolist())
        return done_vids

    def get_active_observations(self) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.BoolTensor]:
        # vids: [N_active], obs: [N_active, obs_dim], action_mask: [N_active, A]
        vids = torch.where(self.vehicle_active & (self.vehicle_edge < 0))[0]
        n = vids.numel()
        obs_dim = self.max_out * 3 + 3
        if n == 0:
            return vids, torch.zeros((0, obs_dim), dtype=torch.float32, device=self.device), torch.zeros((0, self.max_out), dtype=torch.bool, device=self.device)

        nodes = self.vehicle_node[vids]
        out_edges = self.out_edges_padded[nodes]  # [N, A]
        out_mask = self.out_edges_mask[nodes]  # [N, A]

        safe_idx = torch.clamp(out_edges, min=0)
        edge_tt = self._edge_travel_time()

        out_q = self.edge_queues[safe_idx]
        out_t = edge_tt[safe_idx]
        out_cap = self.edge_capacity[safe_idx]

        out_q = out_q * out_mask.float()
        out_t = out_t * out_mask.float()
        out_cap = out_cap * out_mask.float()

        local_cong = (out_q / torch.clamp(out_cap, min=1.0)).sum(dim=1) / torch.clamp(out_mask.sum(dim=1).float(), min=1.0)
        global_cong = torch.full((n,), float((self.edge_queues.sum() / max(self.total_capacity, 1.0)).item()), device=self.device)
        time_frac = torch.full((n,), float(self.time_step / max(self.max_steps, 1)), device=self.device)

        obs = torch.cat([out_q, out_t, out_cap, local_cong[:, None], global_cong[:, None], time_frac[:, None]], dim=1)
        return vids, obs, out_mask

    def step(self, action_dict: Dict[int, int]) -> Tuple[torch.LongTensor, torch.FloatTensor, torch.BoolTensor, Dict[str, Any]]:
        acted_vids, action_penalties = self._apply_actions(action_dict)
        exited = self._advance_vehicles()
        completed = self._complete_vehicles(exited)

        self.time_step += 1
        self._spawn_vehicles()

        vids, obs, action_mask = self.get_active_observations()

        rewards = torch.full((vids.numel(),), -1.0, dtype=torch.float32, device=self.device)
        if self.congestion_penalty_weight > 0.0:
            global_pen = self.congestion_penalty_weight * (self.edge_queues.sum() / max(self.total_capacity, 1.0))
            rewards -= global_pen

        if acted_vids.numel() > 0 and vids.numel() > 0:
            penalty_map = {int(v.item()): float(action_penalties[i].item()) for i, v in enumerate(acted_vids)}
            if penalty_map:
                pen = torch.tensor([penalty_map.get(int(v.item()), 0.0) for v in vids], dtype=torch.float32, device=self.device)
                rewards += pen

        if completed.numel() > 0 and vids.numel() > 0:
            done_set = set(completed.tolist())
            bonus = torch.tensor([self.completion_bonus if int(v.item()) in done_set else 0.0 for v in vids], dtype=torch.float32, device=self.device)
            rewards += bonus

        done = self.time_step >= self.max_steps
        info = {
            "time_step": self.time_step,
            "active_vehicles": int(self.vehicle_active.sum().item()),
            "completed_count": self.completed_count,
            "mean_queue": float(self.edge_queues.mean().item()),
            "episode_metrics": self.get_episode_metrics() if done else None,
        }
        return vids, obs, action_mask, {"rewards": rewards, "done": done, "info": info}

    def get_episode_metrics(self) -> Dict[str, float]:
        tt = torch.tensor(self.completed_travel_times, dtype=torch.float32)
        ff = torch.tensor(self.completed_free_flow_times, dtype=torch.float32)
        mean_tt = float(tt.mean().item()) if tt.numel() > 0 else 0.0
        delay = float(torch.clamp(tt - ff, min=0.0).sum().item()) if tt.numel() > 0 else 0.0
        return {
            "mean_travel_time": mean_tt,
            "total_system_delay": delay,
            "throughput": float(self.completed_count),
            "congestion_ratio": float((self.edge_queues / torch.clamp(self.edge_capacity, min=1.0)).mean().item()),
            "episode_length": float(self.time_step),
        }
