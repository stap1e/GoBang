from pathlib import Path

import numpy as np

from aigobang.agent import PolicyValueNet
from aigobang.train.checkpoint import load_checkpoint, load_model_from_checkpoint, save_checkpoint
from aigobang.train.replay_buffer import ReplayBuffer, TrainingExample
from aigobang.train.trainer import Trainer


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    network = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    best_model = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    trainer = Trainer(network, learning_rate=1e-3, weight_decay=1e-4)
    buffer = ReplayBuffer(16)
    example = TrainingExample(state=np.zeros((4, 5, 5), dtype=np.float32), policy=np.ones(25, dtype=np.float32) / 25.0, value=1.0)
    buffer.extend([example])

    path = tmp_path / 'checkpoint.pt'
    save_checkpoint(
        path,
        iteration=3,
        config={'board_size': 5, 'model': {'channels': 8, 'num_res_blocks': 1}},
        network=network,
        best_model=best_model,
        trainer=trainer,
        buffer=buffer,
        history=[{'iteration': 3, 'eval_win_rate': 0.5}],
    )

    restored_network = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    restored_best = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    restored_trainer = Trainer(restored_network, learning_rate=1e-3, weight_decay=1e-4)
    restored_buffer = ReplayBuffer(1)

    metadata = load_checkpoint(
        path,
        network=restored_network,
        best_model=restored_best,
        trainer=restored_trainer,
        buffer=restored_buffer,
    )
    assert metadata['iteration'] == 3
    assert len(restored_buffer) == 1
    assert metadata['history'][0]['eval_win_rate'] == 0.5


def test_load_model_from_checkpoint_returns_inference_model_and_rules(tmp_path: Path) -> None:
    network = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    best_model = PolicyValueNet(board_size=5, channels=8, num_res_blocks=1)
    trainer = Trainer(network, learning_rate=1e-3, weight_decay=1e-4)
    buffer = ReplayBuffer(16)
    path = tmp_path / 'checkpoint.pt'

    save_checkpoint(
        path,
        iteration=7,
        config={
            'board_size': 5,
            'win_length': 4,
            'enable_forbidden_moves': True,
            'forbidden_player': 1,
            'model': {'channels': 8, 'num_res_blocks': 1},
        },
        network=network,
        best_model=best_model,
        trainer=trainer,
        buffer=buffer,
        history=[],
    )

    loaded = load_model_from_checkpoint(path)
    assert loaded.iteration == 7
    assert loaded.state_key == 'best_model_state'
    assert loaded.rule_config.board_size == 5
    assert loaded.rule_config.win_length == 4
    assert loaded.rule_config.enable_forbidden_moves is True
    assert loaded.model.board_size == 5
    assert loaded.model.training is False
