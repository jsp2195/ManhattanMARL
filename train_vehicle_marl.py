from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from ppo_trainer import PPOConfig, PPOTrainer
from traffic_env import ManhattanTrafficEnv
from utils.graph_utils import load_manhattan_graph
from utils.seed import set_seed
from vehicle_policy import SharedVehiclePolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    cfg["seed"] = seed
    cfg["env"]["seed"] = seed
    set_seed(seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    graph_data = load_manhattan_graph(cfg["graph_path"], cfg.get("graph", {}))
    env = ManhattanTrafficEnv(graph_data, cfg["env"], device=device)

    obs_dim = graph_data.max_out_degree * 3 + 3
    action_dim = graph_data.max_out_degree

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
        learning_rate=float(cfg["ppo"]["learning_rate"]),
        epochs=int(cfg["ppo"]["epochs"]),
        minibatch_size=int(cfg["ppo"]["minibatch_size"]),
        max_grad_norm=float(cfg["ppo"].get("max_grad_norm", 0.5)),
        value_clip_eps=float(cfg["ppo"].get("value_clip_eps", 0.2)),
    )

    trainer = PPOTrainer(env=env, policy=policy, config=ppo_cfg, device=device)
    episodes = int(args.episodes if args.episodes is not None else cfg["training_episodes"])

    for ep in range(episodes):
        metrics = trainer.run_episode_and_update(ep)
        metrics["episode"] = ep
        print(json.dumps(metrics))

    out_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "vehicle_policy.pt"
    torch.save(policy.state_dict(), ckpt)
    print(json.dumps({"checkpoint": str(ckpt)}))


if __name__ == "__main__":
    main()
