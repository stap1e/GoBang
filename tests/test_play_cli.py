from aigobang.agent import MCTSPlayer, PolicyValueNet
from aigobang.tools.play_cli import build_mcts_player, player_side_name


def test_build_mcts_player_applies_simulation_override() -> None:
    network = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    player = build_mcts_player(network, simulations=3, device="cpu")
    assert isinstance(player, MCTSPlayer)
    assert player.runner.config.num_simulations == 3
    assert player.runner.config.temperature_moves == 0


def test_player_side_name() -> None:
    assert player_side_name(1) == "Black"
    assert player_side_name(-1) == "White"
