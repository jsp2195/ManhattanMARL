from __future__ import annotations

import torch
from torch import nn


class SharedVehiclePolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int], centralized_critic: bool = False) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.centralized_critic = centralized_critic

        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.actor_head = nn.Linear(in_dim, action_dim)
        self.value_head = nn.Linear(in_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs: [B, obs_dim] -> logits: [B, action_dim], value: [B]"""
        x = self.backbone(obs)
        logits = self.actor_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value
