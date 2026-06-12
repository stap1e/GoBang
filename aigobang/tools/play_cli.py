from __future__ import annotations

import argparse

from aigobang.agent import HumanPlayer, MCTSConfig, MCTSPlayer, MCTSRunner, PolicyValueNet, RandomPlayer
from aigobang.env import Board, RuleConfig
from aigobang.train.checkpoint import load_model_from_checkpoint


SYMBOLS = {
    Board.EMPTY: ".",
    Board.BLACK: "X",
    Board.WHITE: "O",
}


def render(board: Board) -> str:
    header = "   " + " ".join(f"{i:2d}" for i in range(board.size))
    rows = [header]
    for row in range(board.size):
        cells = " ".join(f" {SYMBOLS[int(board.grid[row, col])]}" for col in range(board.size))
        rows.append(f"{row:2d} {cells}")
    return "\n".join(rows)


def build_mcts_player(network, simulations: int | None, device: str) -> MCTSPlayer:
    config = MCTSConfig(temperature_moves=0)
    if simulations is not None:
        config.num_simulations = simulations
    return MCTSPlayer(MCTSRunner(network, config, device=device), add_noise=False)


def player_side_name(player: int) -> str:
    return "Black" if player == Board.BLACK else "White"


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Gomoku in the terminal.")
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--opponent", choices=["random", "mcts"], default="mcts")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a trained checkpoint to use for the MCTS opponent.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for checkpoint/MCTS inference.")
    parser.add_argument("--human-side", choices=["black", "white"], default="black")
    parser.add_argument("--mcts-simulations", type=int, default=None, help="Override simulations per MCTS move for local play.")
    parser.add_argument("--forbidden-moves", action="store_true", help="Enable black forbidden-move rules when no checkpoint is loaded.")
    args = parser.parse_args()

    if args.checkpoint:
        loaded = load_model_from_checkpoint(args.checkpoint, device=args.device, use_best=True)
        rule_config = loaded.rule_config
        network = loaded.model
        print(
            "Loaded checkpoint "
            f"{loaded.path} (iteration={loaded.iteration}, state={loaded.state_key}, "
            f"board_size={rule_config.board_size}, win_length={rule_config.win_length}, "
            f"forbidden_moves={rule_config.enable_forbidden_moves})"
        )
    else:
        rule_config = RuleConfig(board_size=args.size, win_length=5, enable_forbidden_moves=args.forbidden_moves)
        network = PolicyValueNet(board_size=args.size).to(args.device)

    board = Board(rule_config)
    human = HumanPlayer()
    human_side = Board.BLACK if args.human_side == "black" else Board.WHITE

    if args.opponent == "random":
        opponent = RandomPlayer()
    else:
        opponent = build_mcts_player(network, args.mcts_simulations, args.device)

    print(
        f"Game started: board_size={board.size}, opponent={args.opponent}, "
        f"human_side={player_side_name(human_side)}, forbidden_moves={rule_config.enable_forbidden_moves}"
    )

    while True:
        print(render(board))
        player = human if board.current_player == human_side else opponent
        if player is human:
            print(f"Your turn ({player_side_name(board.current_player)}).")
        else:
            print(f"AI turn ({player_side_name(board.current_player)}).")
        action = player.select_action(board)
        result = board.apply_action(action)
        if result.terminated:
            print(render(board))
            if result.is_draw:
                print("Game finished: draw")
            else:
                side = "Black" if result.winner == Board.BLACK else "White"
                print(f"Game finished: {side} wins")
            break


if __name__ == "__main__":
    main()
