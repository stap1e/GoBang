from aigobang.env import Board, RuleConfig


def make_board() -> Board:
    return Board(RuleConfig(board_size=9, win_length=5, enable_forbidden_moves=True))


def test_black_overline_is_forbidden() -> None:
    board = make_board()
    row = 4
    for col in range(1, 6):
        board.grid[row, col] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(row, 6)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.forbidden is True
    assert analysis.reason == "overline"


def test_double_four_is_forbidden_for_black() -> None:
    board = make_board()
    for col in (2, 3, 5):
        board.grid[4, col] = Board.BLACK
    for row in (2, 3, 5):
        board.grid[row, 4] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(4, 4)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.forbidden is True
    assert analysis.reason == "double_four"


def test_double_three_is_forbidden_for_black() -> None:
    board = make_board()
    for col in (3, 5):
        board.grid[4, col] = Board.BLACK
    for row in (3, 5):
        board.grid[row, 4] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(4, 4)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.forbidden is True
    assert analysis.reason == "double_three"


def test_white_is_not_limited_by_black_forbidden_rules() -> None:
    board = make_board()
    row = 4
    for col in range(1, 6):
        board.grid[row, col] = Board.WHITE
    board.current_player = Board.WHITE
    action = board.coord_to_action(row, 6)
    assert board.is_action_legal(action) is True


def test_diagonal_overline_is_forbidden() -> None:
    board = make_board()
    for offset in range(1, 6):
        board.grid[offset, offset] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(6, 6)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.reason == "overline"
    assert analysis.is_overline is True


def test_edge_double_three_is_forbidden() -> None:
    board = make_board()
    for row, col in ((1, 1), (1, 3), (2, 2), (3, 2)):
        board.grid[row, col] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(1, 2)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.reason == "double_three"


def test_diagonal_double_four_is_forbidden() -> None:
    board = make_board()
    for row, col in ((2, 2), (3, 3), (5, 5), (2, 6), (3, 5), (5, 3)):
        board.grid[row, col] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(4, 4)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.reason == "double_four"


def test_exact_five_remains_legal_when_forbidden_rules_enabled() -> None:
    board = make_board()
    for col in range(1, 5):
        board.grid[4, col] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(4, 5)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.forbidden is False
    assert analysis.exact_five is True


def test_black_exact_diagonal_five_is_legal_near_edge() -> None:
    board = make_board()
    for row, col in ((1, 1), (2, 2), (3, 3), (4, 4)):
        board.grid[row, col] = Board.BLACK
    board.current_player = Board.BLACK
    action = board.coord_to_action(5, 5)
    analysis = board.analyze_forbidden_move(action)
    assert analysis.forbidden is False
    assert analysis.exact_five is True
