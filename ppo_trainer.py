from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.distributions import Categorical

from traffic_env import ManhattanTrafficEnv
from vehicle_policy import SharedVehiclePolicy


@dataclass
class PPOConfig:
    gamma: float
    gae_lambda: float
    clip_eps: float
    ent_coef: float
    vf_coef: float
    lr: float
    epochs: int
    minibatch_size: int
    max_grad_norm: float


class PPOTrainer:
    def __init__(self, policy: SharedVehiclePolicy, env: ManhattanTrafficEnv, cfg: PPOConfig, device: torch.device) -> None:
        self.policy = policy
        self.env = env
        self.cfg = cfg
        self.device = device
        self.optim = Adam(self.policy.parameters(), lr=cfg.lr)
        self.running_reward_std = 1.0

    def _action_mask(self, vehicle_ids: List[int]) -> torch.Tensor:
        mask = torch.zeros((len(vehicle_ids), self.policy.action_dim), dtype=torch.bool, device=self.device)
        for i, vid in enumerate(vehicle_ids):
            node = int(self.env.vehicle_node[vid].item())
            out_edges = self.env.graph_data.node_to_out_edges[node]
            k = min(len(out_edges), self.policy.action_dim)
            if k > 0:
                mask[i, :k] = True
            else:
                mask[i, 0] = True
        return mask

    def _select_actions(self, obs_dict: Dict[int, torch.Tensor]) -> Tuple[Dict[int, int], dict]:
        if not obs_dict:
            return {}, {}
        vids = list(obs_dict.keys())
        obs = torch.stack([obs_dict[v] for v in vids], dim=0).to(self.device)
        logits, values = self.policy(obs)
        mask = self._action_mask(vids)
        masked_logits = logits.masked_fill(~mask, -1e9)
        dist = Categorical(logits=masked_logits)
        local_actions = dist.sample()

        action_dict: Dict[int, int] = {}
        for i, vid in enumerate(vids):
            node = int(self.env.vehicle_node[vid].item())
            out_edges = self.env.graph_data.node_to_out_edges[node]
            if not out_edges:
                continue
            local = int(local_actions[i].item())
            local = min(local, len(out_edges) - 1)
            action_dict[vid] = out_edges[local]

        batch = {
            "vids": vids,
            "obs": obs,
            "values": values.detach(),
            "logp": dist.log_prob(local_actions).detach(),
            "local_actions": local_actions.detach(),
            "mask": mask,
        }
        return action_dict, batch

    def run_episode_and_update(self) -> dict:
        obs_dict = self.env.reset()
        buffers = {k: [] for k in ["obs", "actions", "logp", "value", "reward", "done", "mask"]}

        done = False
        while not done:
            action_dict, batch = self._select_actions(obs_dict)
            next_obs, reward_dict, done, info = self.env.step(action_dict)

            if batch:
                vids = batch["vids"]
                rewards = torch.tensor([reward_dict.get(v, 0.0) for v in vids], dtype=torch.float32, device=self.device)
                dones = torch.full_like(rewards, float(done))

                buffers["obs"].append(batch["obs"])
                buffers["actions"].append(batch["local_actions"])
                buffers["logp"].append(batch["logp"])
                buffers["value"].append(batch["values"])
                buffers["reward"].append(rewards)
                buffers["done"].append(dones)
                buffers["mask"].append(batch["mask"])
            obs_dict = next_obs

        if not buffers["obs"]:
            return info

        obs = torch.cat(buffers["obs"], dim=0)
        actions = torch.cat(buffers["actions"], dim=0)
        old_logp = torch.cat(buffers["logp"], dim=0)
        values = torch.cat(buffers["value"], dim=0)
        rewards = torch.cat(buffers["reward"], dim=0)
        dones = torch.cat(buffers["done"], dim=0)
        masks = torch.cat(buffers["mask"], dim=0)

        reward_std = torch.std(rewards).item()
        self.running_reward_std = 0.95 * self.running_reward_std + 0.05 * max(reward_std, 1e-6)
        rewards = rewards / self.running_reward_std

        adv = torch.zeros_like(rewards)
        last_gae = 0.0
        next_value = 0.0
        for t in reversed(range(rewards.shape[0])):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.cfg.gamma * next_value * non_terminal - values[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_terminal * last_gae
            adv[t] = last_gae
            next_value = values[t].item()

        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = obs.size(0)
        idx = np.arange(n)
        for _ in range(self.cfg.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.cfg.minibatch_size):
                mb_idx = torch.tensor(idx[start : start + self.cfg.minibatch_size], dtype=torch.long, device=self.device)
                mb_obs = obs[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_logp = old_logp[mb_idx]
                mb_adv = adv[mb_idx]
                mb_returns = returns[mb_idx]
                mb_masks = masks[mb_idx]

                logits, vpred = self.policy(mb_obs)
                logits = logits.masked_fill(~mb_masks, -1e9)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(mb_actions)
                ratio = (new_logp - mb_old_logp).exp()

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((vpred - mb_returns) ** 2).mean()
                entropy = dist.entropy().mean()

                loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy

                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                self.optim.step()

        return info
