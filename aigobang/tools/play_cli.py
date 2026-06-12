from __future__ import annotations

import argparse

from aigobang.agent import HumanPlayer, MCTSConfig, MCTSPlayer, MCTSRunner, PolicyValueNet, RandomPlayer
from aigobang.env import Board, RuleConfig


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Gomoku in the terminal.")
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--opponent", choices=["random", "mcts"], default="mcts")
    args = parser.parse_args()

    board = Board(RuleConfig(board_size=args.size, win_length=5, enable_forbidden_moves=False))
    human = HumanPlayer()

    if args.opponent == "random":
        opponent = RandomPlayer()
    else:
        network = PolicyValueNet(board_size=args.size)
        opponent = MCTSPlayer(MCTSRunner(network, MCTSConfig(), device="cpu"), add_noise=False)

    while True:
        print(render(board))
        player = human if board.current_player == Board.BLACK else opponent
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
