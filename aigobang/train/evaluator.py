from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

from aigobang.agent import MCTSConfig, MCTSPlayer, MCTSRunner
from aigobang.env import Board, RuleConfig
from tqdm.auto import tqdm


@dataclass(slots=True)
class EvaluationSummary:
    win_rate: float
    challenger_wins: int
    incumbent_wins: int
    draws: int
    average_moves: float
    games: int
    game_records: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(slots=True)
class CheckpointBattleSummary:
    matches: list[dict]
    standings: list[dict]
    skipped: list[dict]
    games_per_pair: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_models(
    challenger,
    incumbent,
    rule_config: RuleConfig,
    mcts_config: MCTSConfig,
    games: int,
    device: str = "cpu",
    *,
    progress: bool = False,
) -> float:
    return evaluate_models_detailed(challenger, incumbent, rule_config, mcts_config, games, device=device, progress=progress).win_rate


def evaluate_models_detailed(
    challenger,
    incumbent,
    rule_config: RuleConfig,
    mcts_config: MCTSConfig,
    games: int,
    device: str = "cpu",
    *,
    record_games: bool = False,
    challenger_name: str = "challenger",
    incumbent_name: str = "incumbent",
    progress: bool = False,
) -> EvaluationSummary:
    challenger_wins = 0
    incumbent_wins = 0
    draws = 0
    total_moves = 0
    game_records: list[dict] = []

    iterator = range(games)
    if progress:
        iterator = tqdm(iterator, desc="eval games", unit="game", leave=False)
    for game_idx in iterator:
        board = Board(rule_config)
        first_is_challenger = game_idx % 2 == 0
        challenger_player = MCTSPlayer(MCTSRunner(challenger, mcts_config, device=device), add_noise=False)
        incumbent_player = MCTSPlayer(MCTSRunner(incumbent, mcts_config, device=device), add_noise=False)
        moves: list[dict] = []

        while True:
            if board.current_player == Board.BLACK:
                player = challenger_player if first_is_challenger else incumbent_player
                player_name = challenger_name if first_is_challenger else incumbent_name
            else:
                player = incumbent_player if first_is_challenger else challenger_player
                player_name = incumbent_name if first_is_challenger else challenger_name
            action = player.select_action(board)
            row, col = board.action_to_coord(action)
            if record_games:
                moves.append(
                    {
                        "move_index": len(moves) + 1,
                        "player": player_name,
                        "stone": int(board.current_player),
                        "action": int(action),
                        "coord": [int(row), int(col)],
                    }
                )
            result = board.apply_action(action)
            if result.terminated:
                total_moves += board.move_count
                if result.winner != 0:
                    challenger_color = Board.BLACK if first_is_challenger else Board.WHITE
                    if result.winner == challenger_color:
                        challenger_wins += 1
                    else:
                        incumbent_wins += 1
                else:
                    draws += 1
                if record_games:
                    game_records.append(
                        {
                            "game_index": game_idx + 1,
                            "challenger_color": "black" if first_is_challenger else "white",
                            "incumbent_color": "white" if first_is_challenger else "black",
                            "winner": int(result.winner),
                            "winner_label": _winner_label(result.winner, first_is_challenger, challenger_name, incumbent_name),
                            "is_draw": bool(result.is_draw),
                            "moves": moves,
                            "board_size": rule_config.board_size,
                            "win_length": rule_config.win_length,
                        }
                    )
                break

    score = challenger_wins + draws * 0.5
    return EvaluationSummary(
        win_rate=score / games if games else 0.0,
        challenger_wins=challenger_wins,
        incumbent_wins=incumbent_wins,
        draws=draws,
        average_moves=total_moves / games if games else 0.0,
        games=games,
        game_records=game_records,
    )


def clone_model(model):
    return copy.deepcopy(model)


def _winner_label(winner: int, first_is_challenger: bool, challenger_name: str, incumbent_name: str) -> str:
    if winner == 0:
        return "draw"
    challenger_color = Board.BLACK if first_is_challenger else Board.WHITE
    return challenger_name if winner == challenger_color else incumbent_name
