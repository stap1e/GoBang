import numpy as np

from aigobang.env import Board, RuleConfig, encode_board


def test_encoder_returns_expected_planes() -> None:
    board = Board(RuleConfig(board_size=5, win_length=4))
    board.apply_action(0)
    encoded = encode_board(board)

    assert encoded.shape == (4, 5, 5)
    assert np.isclose(encoded[1, 0, 0], 1.0)
    assert np.isclose(encoded[2, 0, 0], 1.0)
    assert np.all(encoded[3] == 0.0)
