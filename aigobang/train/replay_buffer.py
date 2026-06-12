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

    def __len__(self) -> int:
        return len(self._items)
