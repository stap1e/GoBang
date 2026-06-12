from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from aigobang.agent import MCTSConfig, MCTSRunner
from aigobang.env import Board, RuleConfig, encode_board

from .replay_buffer import TrainingExample


@dataclass(slots=True)
class SelfPlayResult:
    examples: list[TrainingExample]
    winner: int
    moves: int


def generate_self_play_game(
    network: torch.nn.Module,
    rule_config: RuleConfig,
    mcts_config: MCTSConfig,
    device: str = "cpu",
) -> SelfPlayResult:
    board = Board(rule_config)
    runner = MCTSRunner(network=network, config=mcts_config, device=device)
    trajectory: list[tuple[np.ndarray, np.ndarray, int]] = []

    while True:
        state = encode_board(board)
        policy = runner.search(board, add_noise=True)
        trajectory.append((state, policy, board.current_player))
        action = runner.select_action(policy, board.move_count)
        result = board.apply_action(action)
        if result.terminated:
            winner = result.winner
            break

    examples: list[TrainingExample] = []
    for state, policy, player in trajectory:
        value = 0.0 if winner == 0 else (1.0 if winner == player else -1.0)
        examples.extend(_augment_example(state, policy, value, board.size))
    return SelfPlayResult(examples=examples, winner=winner, moves=board.move_count)


def _augment_example(state: np.ndarray, policy: np.ndarray, value: float, size: int) -> list[TrainingExample]:
    policy_grid = policy.reshape(size, size)
    augmented: list[TrainingExample] = []

    for k in range(4):
        rotated_state = np.rot90(state, k=k, axes=(1, 2)).copy()
        rotated_policy = np.rot90(policy_grid, k=k).copy().reshape(-1)
        augmented.append(TrainingExample(rotated_state, rotated_policy, value))

        flipped_state = np.flip(rotated_state, axis=2).copy()
        flipped_policy = np.flip(rotated_policy.reshape(size, size), axis=1).copy().reshape(-1)
        augmented.append(TrainingExample(flipped_state, flipped_policy, value))

    return augmented
