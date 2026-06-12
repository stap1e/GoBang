from pathlib import Path

from aigobang.agent import MCTSConfig, PolicyValueNet
from aigobang.train.checkpoint import save_checkpoint
from aigobang.train.checkpoint_eval import evaluate_checkpoint_round_robin
from aigobang.train.replay_buffer import ReplayBuffer
from aigobang.train.trainer import Trainer


def write_checkpoint(path: Path) -> None:
    network = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    best_model = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    trainer = Trainer(network, learning_rate=1e-3, weight_decay=1e-4)
    buffer = ReplayBuffer(8)
    save_checkpoint(
        path,
        iteration=1,
        config={
            "board_size": 5,
            "win_length": 4,
            "enable_forbidden_moves": False,
            "model": {"channels": 8, "num_res_blocks": 1},
            "mcts": {
                "num_simulations": 2,
                "c_puct": 1.5,
                "dirichlet_alpha": 0.3,
                "dirichlet_epsilon": 0.25,
                "temperature_moves": 4,
            },
        },
        network=network,
        best_model=best_model,
        trainer=trainer,
        buffer=buffer,
        history=[],
    )


def test_checkpoint_round_robin_runs(tmp_path: Path) -> None:
    checkpoint_a = tmp_path / "iter_0001.pt"
    checkpoint_b = tmp_path / "iter_0002.pt"
    write_checkpoint(checkpoint_a)
    write_checkpoint(checkpoint_b)
    summary = evaluate_checkpoint_round_robin(
        [str(checkpoint_a), str(checkpoint_b)],
        games_per_pair=2,
        device="cpu",
        mcts_config=MCTSConfig(num_simulations=2, c_puct=1.5, dirichlet_alpha=0.3, dirichlet_epsilon=0.25, temperature_moves=0),
    )
    assert len(summary["matches"]) == 1
    assert len(summary["standings"]) == 2
    assert "elo" in summary["standings"][0]
    assert summary["standings"][0]["elo_history"][0]["elo"] == 1000.0
    assert "challenger_elo_delta" in summary["matches"][0]
    assert summary["matches"][0]["summary"]["game_records"]
