from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random

import numpy as np


@dataclass(slots=True)
class TrainingExample:
    state: np.ndarray
    policy: np.ndarray
    value: float

    def to_dict(self) -> dict:
        return {"state": self.state, "policy": self.policy, "value": self.value}

    @classmethod
    def from_dict(cls, payload: dict) -> "TrainingExample":
        return cls(
            state=np.asarray(payload["state"], dtype=np.float32),
            policy=np.asarray(payload["policy"], dtype=np.float32),
            value=float(payload["value"]),
        )


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._items: deque[TrainingExample] = deque(maxlen=capacity)

    def extend(self, items: list[TrainingExample]) -> None:
        self._items.extend(items)

    def sample(self, batch_size: int) -> list[TrainingExample]:
        if batch_size > len(self._items):
            batch_size = len(self._items)
        return random.sample(list(self._items), batch_size)

    def state_dict(self) -> dict:
        return {"capacity": self.capacity, "items": [item.to_dict() for item in self._items]}

    def load_state_dict(self, payload: dict) -> None:
        self.capacity = int(payload.get("capacity", self.capacity))
        self._items = deque((TrainingExample.from_dict(item) for item in payload.get("items", [])), maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._items)
