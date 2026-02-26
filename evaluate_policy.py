from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import yaml

from baselines.greedy_queue import GreedyQueuePolicy
from baselines.random_policy import RandomPolicy
from baselines.shortest_path import ShortestPathPolicy
from traffic_env import ManhattanTrafficEnv
from utils.graph_utils import load_manhattan_graph
from utils.metrics import average_travel_time, throughput, congestion_ratio
from utils.seed import set_global_seed
from vehicle_policy import SharedVehiclePolicy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--policy_path", type=str, default="checkpoints/vehicle_policy.pt")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--mode", type=str, choices=["rl", "shortest", "random", "greedy"], default="rl")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def rl_actions(env: ManhattanTrafficEnv, policy: SharedVehiclePolicy, obs_dict: dict, device: torch.device) -> dict:
    if not obs_dict:
        return {}
    vids = list(obs_dict.keys())
    obs = torch.stack([obs_dict[v] for v in vids]).to(device)
    logits, _ = policy(obs)
    out = {}
    for i, vid in enumerate(vids):
        node = int(env.vehicle_node[vid].item())
        edges = env.graph_data.node_to_out_edges[node]
        if not edges:
            continue
        local_logits = logits[i, : len(edges)]
        idx = int(torch.argmax(local_logits).item())
        out[vid] = edges[idx]
    return out


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_global_seed(seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    graph = load_manhattan_graph(cfg["graph_path"], cfg.get("graph", {}))
    env = ManhattanTrafficEnv(graph, cfg["env"], device=device)

    obs_dim = graph.max_out_degree * 3 + 3
    action_dim = graph.max_out_degree

    policy = None
    baseline = None
    if args.mode == "rl":
        policy = SharedVehiclePolicy(obs_dim, action_dim, list(cfg["model"]["hidden_sizes"])).to(device)
        policy.load_state_dict(torch.load(args.policy_path, map_location=device))
        policy.eval()
    elif args.mode == "shortest":
        baseline = ShortestPathPolicy(env)
    elif args.mode == "random":
        baseline = RandomPolicy(seed=seed)
    else:
        baseline = GreedyQueuePolicy()

    episodes = int(args.episodes if args.episodes is not None else cfg["evaluation_episodes"])
    ep_travel = []
    ep_completion = []

    for _ in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            vids = list(obs.keys())
            if args.mode == "rl":
                actions = rl_actions(env, policy, obs, device)
            else:
                actions = baseline.select_action(env, vids)
            obs, _, done, _ = env.step(actions)

        tt = torch.tensor(env.travel_times, dtype=torch.float32)
        ep_travel.append(average_travel_time(tt))
        ep_completion.append(throughput(env.total_completed, env.time_step))

    result = {
        "mode": args.mode,
        "episodes": episodes,
        "mean_travel_time": float(np.mean(ep_travel) if ep_travel else 0.0),
        "total_system_delay": float(np.sum(ep_travel)),
        "congestion_ratio": congestion_ratio(env.edge_queues, env.edge_capacity),
        "completion_rate": float(np.mean(ep_completion) if ep_completion else 0.0),
        "stability": float(np.std(ep_travel) if ep_travel else 0.0),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
