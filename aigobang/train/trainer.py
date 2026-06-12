from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .replay_buffer import ReplayBuffer


class Trainer:
    def __init__(self, network: torch.nn.Module, learning_rate: float, weight_decay: float, device: str = "cpu") -> None:
        self.network = network.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.value_loss = nn.MSELoss()

    def train_steps(self, buffer: ReplayBuffer, batch_size: int, steps: int) -> dict[str, float]:
        if len(buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0}

        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0}
        actual_steps = 0

        for _ in range(steps):
            batch = buffer.sample(batch_size)
            if not batch:
                continue
            states = torch.tensor(np.stack([item.state for item in batch]), dtype=torch.float32, device=self.device)
            target_policy = torch.tensor(np.stack([item.policy for item in batch]), dtype=torch.float32, device=self.device)
            target_value = torch.tensor([item.value for item in batch], dtype=torch.float32, device=self.device)

            self.network.train()
            logits, values = self.network(states)
            policy_loss = -(target_policy * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            value_loss = self.value_loss(values, target_value)
            total_loss = policy_loss + value_loss

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            self.optimizer.step()

            metrics["policy_loss"] += float(policy_loss.item())
            metrics["value_loss"] += float(value_loss.item())
            metrics["total_loss"] += float(total_loss.item())
            actual_steps += 1

        if actual_steps == 0:
            return metrics
        return {key: value / actual_steps for key, value in metrics.items()}
