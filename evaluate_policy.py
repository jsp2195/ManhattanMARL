from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from baselines.greedy_queue import GreedyQueuePolicy
from baselines.random_policy import RandomPolicy
from baselines.shortest_path import ShortestPathPolicy
from traffic_env import ManhattanTrafficEnv
from utils.graph_utils import load_manhattan_graph
from utils.metrics import congestion_ratio, mean_travel_time, throughput, total_system_delay
from utils.seed import set_seed
from vehicle_policy import SharedVehiclePolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--policy_path", type=str, default="checkpoints/vehicle_policy.pt")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--mode", type=str, choices=["rl", "shortest", "random", "greedy"], default="rl")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default="evaluation_metrics.json")
    return parser.parse_args()


def rl_select_actions(env: ManhattanTrafficEnv, policy: SharedVehiclePolicy, vids: torch.LongTensor, obs: torch.FloatTensor, mask: torch.BoolTensor) -> dict:
    if vids.numel() == 0:
        return {}
    logits, _ = policy(obs)
    logits = logits.masked_fill(~mask, -1e9)
    actions = torch.argmax(logits, dim=1)

    out = {}
    for i in range(vids.numel()):
        vid = int(vids[i].item())
        node = int(env.vehicle_node[vid].item())
        choices = env.graph_data.node_to_out_edges[node]
        if not choices:
            continue
        local = min(int(actions[i].item()), len(choices) - 1)
        out[vid] = choices[local]
    return out


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    cfg["env"]["seed"] = seed
    set_seed(seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    graph_data = load_manhattan_graph(cfg["graph_path"], cfg.get("graph", {}))
    env = ManhattanTrafficEnv(graph_data, cfg["env"], device=device)

    obs_dim = graph_data.max_out_degree * 3 + 3
    action_dim = graph_data.max_out_degree

    policy = None
    baseline = None
    if args.mode == "rl":
        policy = SharedVehiclePolicy(obs_dim, action_dim, list(cfg["model"]["hidden_sizes"])).to(device)
        policy.load_state_dict(torch.load(args.policy_path, map_location=device))
        policy.eval()
    elif args.mode == "shortest":
        baseline = ShortestPathPolicy(env)
    elif args.mode == "random":
        baseline = RandomPolicy(seed)
    else:
        baseline = GreedyQueuePolicy()

    episodes = int(args.episodes if args.episodes is not None else cfg["evaluation_episodes"])
    per_episode = []

    for ep in range(episodes):
        vids, obs, mask = env.reset(episode_idx=ep)
        done = False
        while not done:
            if args.mode == "rl":
                action_dict = rl_select_actions(env, policy, vids, obs, mask)
            else:
                action_dict = baseline.select_action(env, vids.tolist())
            vids, obs, mask, out = env.step(action_dict)
            done = bool(out["done"])

        tt = torch.tensor(env.completed_travel_times, dtype=torch.float32)
        ff = torch.tensor(env.completed_free_flow_times, dtype=torch.float32)
        ep_metrics = {}
        ep_metrics.update(mean_travel_time(tt))
        ep_metrics.update(total_system_delay(tt, ff))
        ep_metrics.update(throughput(env.completed_count))
        ep_metrics.update(congestion_ratio(env.edge_queues, env.edge_capacity))
        ep_metrics["episode"] = ep
        print(json.dumps(ep_metrics))
        per_episode.append(ep_metrics)

    summary = {
        "mode": args.mode,
        "episodes": episodes,
        "mean_travel_time": float(np.mean([m["mean_travel_time"] for m in per_episode])) if per_episode else 0.0,
        "total_system_delay": float(np.sum([m["total_system_delay"] for m in per_episode])) if per_episode else 0.0,
        "throughput": float(np.mean([m["throughput"] for m in per_episode])) if per_episode else 0.0,
        "congestion_ratio": float(np.mean([m["congestion_ratio"] for m in per_episode])) if per_episode else 0.0,
        "stability": float(np.std([m["mean_travel_time"] for m in per_episode])) if per_episode else 0.0,
    }
    print(json.dumps(summary))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "episodes": per_episode}, f, indent=2)


if __name__ == "__main__":
    main()
