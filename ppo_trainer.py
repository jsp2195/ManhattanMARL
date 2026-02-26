from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.optim import Adam

from traffic_env import ManhattanTrafficEnv
from vehicle_policy import SharedVehiclePolicy


@dataclass
class PPOConfig:
    gamma: float
    gae_lambda: float
    clip_eps: float
    ent_coef: float
    vf_coef: float
    learning_rate: float
    epochs: int
    minibatch_size: int
    max_grad_norm: float
    value_clip_eps: float


class PPOTrainer:
    def __init__(self, env: ManhattanTrafficEnv, policy: SharedVehiclePolicy, config: PPOConfig, device: torch.device) -> None:
        self.env = env
        self.policy = policy
        self.config = config
        self.device = device
        self.optimizer = Adam(self.policy.parameters(), lr=config.learning_rate)
        self.reward_scale = 1.0

    def _sample_actions(self, obs: torch.Tensor, action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.policy(obs)
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=masked_logits)
        actions = dist.sample()
        logp = dist.log_prob(actions)
        return actions, logp, values

    def run_episode_and_update(self, episode_idx: int) -> Dict[str, float]:
        vids, obs, action_mask = self.env.reset(episode_idx=episode_idx)

        obs_buf = []
        act_buf = []
        logp_buf = []
        val_buf = []
        rew_buf = []
        done_buf = []
        mask_buf = []

        done = False
        while not done:
            if vids.numel() == 0:
                vids, obs, action_mask, step_out = self.env.step({})
                done = bool(step_out["done"])
                continue

            actions, logp, values = self._sample_actions(obs, action_mask)

            action_dict = {}
            for i in range(vids.numel()):
                vid = int(vids[i].item())
                node = int(self.env.vehicle_node[vid].item())
                out = self.env.graph_data.node_to_out_edges[node]
                if not out:
                    continue
                choice = min(int(actions[i].item()), len(out) - 1)
                action_dict[vid] = out[choice]

            next_vids, next_obs, next_mask, step_out = self.env.step(action_dict)
            rewards = step_out["rewards"]
            done = bool(step_out["done"])

            rstd = float(rewards.std().item()) if rewards.numel() > 0 else 1.0
            self.reward_scale = 0.99 * self.reward_scale + 0.01 * max(rstd, 1e-6)
            rewards = rewards / self.reward_scale

            obs_buf.append(obs)
            act_buf.append(actions)
            logp_buf.append(logp)
            val_buf.append(values)
            rew_buf.append(rewards)
            done_buf.append(torch.full((rewards.numel(),), float(done), device=self.device))
            mask_buf.append(action_mask)

            vids, obs, action_mask = next_vids, next_obs, next_mask

        if not obs_buf:
            return self.env.get_episode_metrics()

        obs_t = torch.cat(obs_buf, dim=0)
        act_t = torch.cat(act_buf, dim=0)
        logp_t = torch.cat(logp_buf, dim=0)
        val_t = torch.cat(val_buf, dim=0)
        rew_t = torch.cat(rew_buf, dim=0)
        done_t = torch.cat(done_buf, dim=0)
        mask_t = torch.cat(mask_buf, dim=0)

        adv = torch.zeros_like(rew_t)
        last_gae = 0.0
        next_value = 0.0
        for t in reversed(range(rew_t.numel())):
            non_terminal = 1.0 - done_t[t]
            delta = rew_t[t] + self.config.gamma * next_value * non_terminal - val_t[t]
            last_gae = delta + self.config.gamma * self.config.gae_lambda * non_terminal * last_gae
            adv[t] = last_gae
            next_value = float(val_t[t].item())

        returns = adv + val_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = obs_t.size(0)
        idx = np.arange(n)

        for _ in range(self.config.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.config.minibatch_size):
                mb = torch.tensor(idx[start : start + self.config.minibatch_size], dtype=torch.long, device=self.device)
                mb_obs = obs_t[mb]
                mb_act = act_t[mb]
                mb_old_logp = logp_t[mb]
                mb_adv = adv[mb]
                mb_ret = returns[mb]
                mb_old_val = val_t[mb]
                mb_mask = mask_t[mb]

                logits, values = self.policy(mb_obs)
                logits = logits.masked_fill(~mb_mask, -1e9)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_pred_clipped = mb_old_val + (values - mb_old_val).clamp(-self.config.value_clip_eps, self.config.value_clip_eps)
                value_loss_1 = (values - mb_ret).pow(2)
                value_loss_2 = (value_pred_clipped - mb_ret).pow(2)
                value_loss = 0.5 * torch.max(value_loss_1, value_loss_2).mean()

                loss = policy_loss + self.config.vf_coef * value_loss - self.config.ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

        return self.env.get_episode_metrics()
