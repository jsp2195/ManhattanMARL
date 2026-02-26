from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from ppo_trainer import PPOTrainer, PPOConfig
from traffic_env import ManhattanTrafficEnv
from utils.graph_utils import load_manhattan_graph
from utils.metrics import average_travel_time, throughput, congestion_ratio
from utils.seed import set_global_seed
from vehicle_policy import SharedVehiclePolicy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    cfg["seed"] = seed
    set_global_seed(seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    graph = load_manhattan_graph(cfg["graph_path"], cfg.get("graph", {}))
    env = ManhattanTrafficEnv(graph, cfg["env"], device=device)

    obs_dim = graph.max_out_degree * 3 + 3
    action_dim = graph.max_out_degree
    policy = SharedVehiclePolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=list(cfg["model"]["hidden_sizes"]),
        centralized_critic=bool(cfg["model"].get("centralized_critic", False)),
    ).to(device)

    ppo_cfg = PPOConfig(
        gamma=float(cfg["ppo"]["gamma"]),
        gae_lambda=float(cfg["ppo"]["gae_lambda"]),
        clip_eps=float(cfg["ppo"]["clip_eps"]),
        ent_coef=float(cfg["ppo"]["ent_coef"]),
        vf_coef=float(cfg["ppo"]["vf_coef"]),
        lr=float(cfg["ppo"]["learning_rate"]),
        epochs=int(cfg["ppo"]["epochs"]),
        minibatch_size=int(cfg["ppo"]["minibatch_size"]),
        max_grad_norm=float(cfg["ppo"]["max_grad_norm"]),
    )
    trainer = PPOTrainer(policy=policy, env=env, cfg=ppo_cfg, device=device)

    episodes = int(args.episodes if args.episodes is not None else cfg["training_episodes"])
    for ep in range(episodes):
        info = trainer.run_episode_and_update()
        tt = torch.tensor(env.travel_times, dtype=torch.float32)
        metrics = {
            "episode": ep,
            "average_travel_time": average_travel_time(tt),
            "total_delay": float(torch.sum(torch.clamp(tt - tt.mean() if tt.numel() > 0 else tt, min=0.0)).item()) if tt.numel() > 0 else 0.0,
            "throughput": throughput(env.total_completed, env.time_step),
            "episode_length": env.time_step,
            "congestion_ratio": congestion_ratio(env.edge_queues, env.edge_capacity),
            "active_vehicles": info.get("active_vehicles", 0),
        }
        print(json.dumps(metrics))

    out_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "vehicle_policy.pt"
    torch.save(policy.state_dict(), ckpt_path)
    print(json.dumps({"checkpoint": str(ckpt_path)}))


if __name__ == "__main__":
    main()
