from __future__ import annotations

import copy

from aigobang.agent import MCTSConfig, MCTSPlayer, MCTSRunner
from aigobang.env import Board, RuleConfig


def evaluate_models(
    challenger,
    incumbent,
    rule_config: RuleConfig,
    mcts_config: MCTSConfig,
    games: int,
    device: str = "cpu",
) -> float:
    challenger_wins = 0.0

    for game_idx in range(games):
        board = Board(rule_config)
        first_is_challenger = game_idx % 2 == 0
        challenger_player = MCTSPlayer(MCTSRunner(challenger, mcts_config, device=device), add_noise=False)
        incumbent_player = MCTSPlayer(MCTSRunner(incumbent, mcts_config, device=device), add_noise=False)

        while True:
            if board.current_player == Board.BLACK:
                player = challenger_player if first_is_challenger else incumbent_player
            else:
                player = incumbent_player if first_is_challenger else challenger_player
            action = player.select_action(board)
            result = board.apply_action(action)
            if result.terminated:
                if result.winner != 0:
                    challenger_color = Board.BLACK if first_is_challenger else Board.WHITE
                    if result.winner == challenger_color:
                        challenger_wins += 1.0
                else:
                    challenger_wins += 0.5
                break

    return challenger_wins / games


def clone_model(model):
    return copy.deepcopy(model)
