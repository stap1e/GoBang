from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from .replay_buffer import ReplayBuffer


class Trainer:
    def __init__(self, network: torch.nn.Module, learning_rate: float, weight_decay: float, device: str = "cpu") -> None:
        self.network = network.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.value_loss = nn.MSELoss()

    def train_steps(self, buffer: ReplayBuffer, batch_size: int, steps: int, progress: bool = False) -> dict[str, float]:
        if len(buffer) == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "total_loss": 0.0,
                "policy_entropy": 0.0,
                "grad_norm": 0.0,
                "learning_rate": self.current_learning_rate(),
            }

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "total_loss": 0.0,
            "policy_entropy": 0.0,
            "grad_norm": 0.0,
            "learning_rate": 0.0,
        }
        actual_steps = 0

        self.network.train()
        iterator = range(steps)
        if progress:
            iterator = tqdm(iterator, desc="train steps", unit="step", leave=False)
        for _ in iterator:
            batch = buffer.sample(batch_size)
            if not batch:
                continue
            states_np = np.asarray([item.state for item in batch], dtype=np.float32)
            target_policy_np = np.asarray([item.policy for item in batch], dtype=np.float32)
            target_value_np = np.asarray([item.value for item in batch], dtype=np.float32)
            states = torch.from_numpy(states_np).to(self.device)
            target_policy = torch.from_numpy(target_policy_np).to(self.device)
            target_value = torch.from_numpy(target_value_np).to(self.device)

            logits, values = self.network(states)
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)
            policy_loss = -(target_policy * log_probs).sum(dim=-1).mean()
            value_loss = self.value_loss(values, target_value)
            total_loss = policy_loss + value_loss
            entropy = -(probs * log_probs).sum(dim=-1).mean()

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            grad_norm = self._compute_grad_norm()
            self.optimizer.step()

            metrics["policy_loss"] += float(policy_loss.item())
            metrics["value_loss"] += float(value_loss.item())
            metrics["total_loss"] += float(total_loss.item())
            metrics["policy_entropy"] += float(entropy.item())
            metrics["grad_norm"] += grad_norm
            metrics["learning_rate"] += self.current_learning_rate()
            actual_steps += 1

        if actual_steps == 0:
            return metrics
        return {key: value / actual_steps for key, value in metrics.items()}

    def current_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, payload: dict) -> None:
        optimizer_state = payload.get("optimizer")
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

    def _compute_grad_norm(self) -> float:
        total = 0.0
        for parameter in self.network.parameters():
            if parameter.grad is None:
                continue
            value = float(parameter.grad.data.norm(2).item())
            total += value * value
        return math.sqrt(total)
