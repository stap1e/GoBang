from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from aigobang.env import Board

from .mcts import MCTSRunner


class BasePlayer(ABC):
    @abstractmethod
    def select_action(self, board: Board) -> int:
        raise NotImplementedError


class RandomPlayer(BasePlayer):
    def select_action(self, board: Board) -> int:
        return int(np.random.choice(board.legal_actions()))


class MCTSPlayer(BasePlayer):
    def __init__(self, runner: MCTSRunner, add_noise: bool = False) -> None:
        self.runner = runner
        self.add_noise = add_noise

    def select_action(self, board: Board) -> int:
        visit_probs = self.runner.search(board, add_noise=self.add_noise)
        return self.runner.select_action(visit_probs, board.move_count)


class HumanPlayer(BasePlayer):
    def select_action(self, board: Board) -> int:
        while True:
            raw = input("Enter move as row,col: ").strip()
            try:
                row_text, col_text = raw.split(",")
                row = int(row_text)
                col = int(col_text)
                action = board.coord_to_action(row, col)
                if board.is_action_legal(action):
                    return action
            except ValueError:
                pass
            print("Invalid move, try again.")
