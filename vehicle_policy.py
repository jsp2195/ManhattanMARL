from __future__ import annotations

import torch
from torch import nn


class SharedVehiclePolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int], centralized_critic: bool = False) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.centralized_critic = centralized_critic

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        self.encoder = nn.Sequential(*layers)

        self.actor = nn.Linear(in_dim, action_dim)
        self.critic = nn.Linear(in_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # obs: [B, obs_dim]
        z = self.encoder(obs)
        # logits: [B, action_dim]
        logits = self.actor(z)
        # values: [B]
        values = self.critic(z).squeeze(-1)
        return logits, values
