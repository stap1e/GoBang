from aigobang.env import Board, RuleConfig


def test_board_reports_horizontal_win() -> None:
    board = Board(RuleConfig(board_size=9, win_length=5))
    moves = [0, 9, 1, 10, 2, 11, 3, 12, 4]
    result = None
    for action in moves:
        result = board.apply_action(action)
    assert result is not None
    assert result.terminated is True
    assert result.winner == Board.BLACK


def test_illegal_move_raises() -> None:
    board = Board(RuleConfig(board_size=9, win_length=5))
    board.apply_action(0)
    try:
        board.apply_action(0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for illegal move")
