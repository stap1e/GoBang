from pathlib import Path

from aigobang.train.pipeline import TrainingPipeline


def make_config(tmp_path: Path) -> dict:
    return {
        'board_size': 5,
        'win_length': 4,
        'enable_forbidden_moves': False,
        'forbidden_player': 1,
        'model': {'channels': 8, 'num_res_blocks': 1},
        'mcts': {
            'num_simulations': 2,
            'c_puct': 1.5,
            'dirichlet_alpha': 0.3,
            'dirichlet_epsilon': 0.25,
            'temperature_moves': 4,
        },
        'training': {
            'device': 'cpu',
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'batch_size': 4,
            'replay_buffer_size': 64,
            'self_play_games_per_iteration': 1,
            'train_steps_per_iteration': 1,
            'eval_games': 2,
            'promotion_win_rate': 0.5,
            'output_dir': str(tmp_path / 'out'),
            'checkpoint_dir': str(tmp_path / 'out' / 'checkpoints'),
            'checkpoint_interval': 1,
            'max_iteration_checkpoints': 2,
            'keep_every_nth_checkpoint': 3,
        },
    }


def test_checkpoint_cleanup_keeps_recent_and_periodic(tmp_path: Path) -> None:
    pipeline = TrainingPipeline(make_config(tmp_path))
    checkpoint_dir = Path(pipeline.checkpoint_dir)
    for iteration in range(1, 7):
        pipeline._save_checkpoint(iteration, f'iter_{iteration:04d}')
    pipeline.last_completed_iteration = 6
    pipeline._cleanup_iteration_checkpoints()
    kept = sorted(path.stem for path in checkpoint_dir.glob('iter_*.pt'))
    assert kept == ['iter_0003', 'iter_0005', 'iter_0006']
