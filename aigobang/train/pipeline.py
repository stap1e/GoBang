from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import yaml
from tqdm.auto import tqdm

from aigobang.agent import MCTSConfig, PolicyValueNet
from aigobang.env import RuleConfig

from .checkpoint import load_checkpoint, save_checkpoint
from .checkpoint_eval import evaluate_checkpoint_round_robin
from .evaluator import evaluate_models_detailed
from .replay_buffer import ReplayBuffer
from .reporting import TrainingReporter
from .self_play import generate_self_play_game
from .trainer import Trainer


class TrainingPipeline:
    def __init__(self, config: dict, resume_from: str | None = None) -> None:
        self.config = config
        self.rule_config = RuleConfig(
            board_size=config["board_size"],
            win_length=config["win_length"],
            enable_forbidden_moves=config["enable_forbidden_moves"],
            forbidden_player=config.get("forbidden_player", 1),
        )
        self.mcts_config = MCTSConfig(**config["mcts"])
        training_config = config.setdefault("training", {})
        self.device = training_config.get("device", "cpu")
        self.output_dir = Path(training_config.get("output_dir", "outputs/default_run"))
        self.checkpoint_dir = Path(training_config.get("checkpoint_dir", self.output_dir / "checkpoints"))
        self.checkpoint_interval = int(training_config.get("checkpoint_interval", 1))
        self.max_iteration_checkpoints = int(training_config.get("max_iteration_checkpoints", 8))
        self.keep_every_nth_checkpoint = int(training_config.get("keep_every_nth_checkpoint", 10))
        self.checkpoint_battle_interval = int(training_config.get("checkpoint_battle_interval", 5))
        self.checkpoint_battle_recent = int(training_config.get("checkpoint_battle_recent", 4))
        self.checkpoint_battle_games = int(training_config.get("checkpoint_battle_games", 4))
        self.summary_snapshot_interval = int(training_config.get("summary_snapshot_interval", 10))
        self.reporter = TrainingReporter(
            self.output_dir,
            summary_snapshot_interval=self.summary_snapshot_interval,
        )
        self.network = PolicyValueNet(
            board_size=self.rule_config.board_size,
            channels=config["model"]["channels"],
            num_res_blocks=config["model"]["num_res_blocks"],
        ).to(self.device)
        self.best_model = deepcopy(self.network)
        self.buffer = ReplayBuffer(training_config["replay_buffer_size"])
        self.trainer = Trainer(
            self.network,
            learning_rate=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
            device=self.device,
        )
        self.history: list[dict] = []
        self.last_completed_iteration = 0
        self.latest_checkpoint_path: str | None = None
        self.best_checkpoint_path: str | None = None
        self.checkpoint_battles: dict = {
            "matches": [],
            "standings": [],
            "skipped": [],
            "games_per_pair": self.checkpoint_battle_games,
            "updated_iteration": 0,
        }

        checkpoint_path = resume_from or training_config.get("resume_from")
        if checkpoint_path:
            self._restore(checkpoint_path)
        self.reporter.write(self.history, self.config, self.runtime_state())

    def run_iteration(self, iteration: int, *, progress: bool = False) -> dict[str, float | int]:
        self_play_examples = 0
        self_play_moves = 0
        black_wins = 0
        white_wins = 0
        draws = 0

        self_play_games = self.config["training"]["self_play_games_per_iteration"]
        self_play_iterator = range(self_play_games)
        if progress:
            self_play_iterator = tqdm(self_play_iterator, desc=f"iter {iteration} self-play", unit="game", leave=False)
        for _ in self_play_iterator:
            result = generate_self_play_game(self.best_model, self.rule_config, self.mcts_config, device=self.device)
            self.buffer.extend(result.examples)
            self_play_examples += len(result.examples)
            self_play_moves += result.moves
            if result.winner == 0:
                draws += 1
            elif result.winner == 1:
                black_wins += 1
            else:
                white_wins += 1

        metrics = self.trainer.train_steps(
            self.buffer,
            batch_size=self.config["training"]["batch_size"],
            steps=self.config["training"]["train_steps_per_iteration"],
            progress=progress,
        )
        evaluation = evaluate_models_detailed(
            challenger=self.network,
            incumbent=self.best_model,
            rule_config=self.rule_config,
            mcts_config=self.mcts_config,
            games=self.config["training"]["eval_games"],
            device=self.device,
            progress=progress,
        )
        promoted = 0
        if evaluation.win_rate >= self.config["training"]["promotion_win_rate"]:
            self.best_model = deepcopy(self.network)
            promoted = 1

        metrics.update(
            {
                "iteration": iteration,
                "buffer_size": len(self.buffer),
                "self_play_examples": self_play_examples,
                "self_play_average_moves": self_play_moves / self_play_games if self_play_games else 0.0,
                "self_play_black_wins": black_wins,
                "self_play_white_wins": white_wins,
                "self_play_draws": draws,
                "eval_win_rate": evaluation.win_rate,
                "eval_challenger_wins": evaluation.challenger_wins,
                "eval_incumbent_wins": evaluation.incumbent_wins,
                "eval_draws": evaluation.draws,
                "eval_average_moves": evaluation.average_moves,
                "promoted": promoted,
            }
        )
        self.last_completed_iteration = iteration
        self.history.append(metrics)

        if promoted:
            best_path = self._save_checkpoint(iteration, label="best")
            self.best_checkpoint_path = str(best_path)
        if iteration % self.checkpoint_interval == 0:
            latest_path = self._save_checkpoint(iteration, label=f"iter_{iteration:04d}")
            self.latest_checkpoint_path = str(latest_path)
            latest_alias = self._save_checkpoint(iteration, label="latest")
            self.latest_checkpoint_path = str(latest_alias)
            self._cleanup_iteration_checkpoints()

        if self.checkpoint_battle_interval > 0 and iteration % self.checkpoint_battle_interval == 0:
            self.checkpoint_battles = self._evaluate_checkpoint_battles()
            self.checkpoint_battles["updated_iteration"] = iteration

        self.reporter.write(self.history, self.config, self.runtime_state())
        return metrics

    def runtime_state(self) -> dict:
        return {
            "latest_checkpoint": self.latest_checkpoint_path,
            "best_checkpoint": self.best_checkpoint_path,
            "last_completed_iteration": self.last_completed_iteration,
            "output_dir": str(self.output_dir),
            "checkpoints": self._list_checkpoints(),
            "checkpoint_policy": {
                "max_iteration_checkpoints": self.max_iteration_checkpoints,
                "keep_every_nth_checkpoint": self.keep_every_nth_checkpoint,
            },
            "checkpoint_battles": self.checkpoint_battles,
        }

    def _save_checkpoint(self, iteration: int, label: str) -> Path:
        path = self.checkpoint_dir / f"{label}.pt"
        return save_checkpoint(
            path,
            iteration=iteration,
            config=self.config,
            network=self.network,
            best_model=self.best_model,
            trainer=self.trainer,
            buffer=self.buffer,
            history=self.history,
        )

    def _restore(self, checkpoint_path: str) -> None:
        metadata = load_checkpoint(
            checkpoint_path,
            network=self.network,
            best_model=self.best_model,
            trainer=self.trainer,
            buffer=self.buffer,
            device=self.device,
        )
        self.history = metadata["history"]
        self.last_completed_iteration = int(metadata["iteration"])
        self.latest_checkpoint_path = str(checkpoint_path)

    def _list_checkpoints(self) -> list[dict[str, int | str]]:
        if not self.checkpoint_dir.exists():
            return []
        checkpoints: list[dict[str, int | str]] = []
        for path in sorted(self.checkpoint_dir.glob("*.pt")):
            label = path.stem
            if label.startswith("iter_") and label[5:].isdigit():
                iteration = int(label[5:])
            elif label in {"latest", "best"}:
                iteration = self.last_completed_iteration
            else:
                iteration = -1
            checkpoints.append({"label": label, "path": str(path), "iteration": iteration})
        checkpoints.sort(key=lambda item: (item["iteration"], item["label"]), reverse=True)
        return checkpoints

    def _cleanup_iteration_checkpoints(self) -> None:
        if self.max_iteration_checkpoints <= 0:
            return
        iteration_paths = []
        for path in self.checkpoint_dir.glob("iter_*.pt"):
            stem = path.stem
            suffix = stem[5:]
            if suffix.isdigit():
                iteration_paths.append((int(suffix), path))
        iteration_paths.sort(reverse=True)
        keep: set[Path] = set()
        for index, (iteration, path) in enumerate(iteration_paths):
            if index < self.max_iteration_checkpoints:
                keep.add(path)
                continue
            if self.keep_every_nth_checkpoint > 0 and iteration % self.keep_every_nth_checkpoint == 0:
                keep.add(path)
        for _, path in iteration_paths:
            if path not in keep and path.exists():
                path.unlink()

    def _evaluate_checkpoint_battles(self) -> dict:
        checkpoint_items = self._list_checkpoints()
        selected: list[str] = []
        for item in checkpoint_items:
            label = str(item["label"])
            path = str(item["path"])
            if label == "latest":
                continue
            if label.startswith("iter_"):
                selected.append(path)
            if len(selected) >= self.checkpoint_battle_recent:
                break
        if self.best_checkpoint_path and self.best_checkpoint_path not in selected:
            selected.append(self.best_checkpoint_path)
        if len(selected) < 2:
            return {
                "matches": [],
                "standings": [],
                "skipped": [],
                "games_per_pair": self.checkpoint_battle_games,
            }
        return evaluate_checkpoint_round_robin(
            selected,
            games_per_pair=self.checkpoint_battle_games,
            device=self.device,
            mcts_config=self.mcts_config,
        )


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-play training pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = TrainingPipeline(config, resume_from=args.resume_from)
    start = pipeline.last_completed_iteration + 1
    stop = args.iterations + 1
    iteration_iterator = range(start, stop)
    show_progress = not args.no_progress
    if show_progress:
        iteration_iterator = tqdm(iteration_iterator, desc="training iterations", unit="iter")
    for iteration in iteration_iterator:
        metrics = pipeline.run_iteration(iteration, progress=show_progress)
        display = {key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()}
        if show_progress:
            iteration_iterator.write(str(display))
        else:
            print(display)
    print(
        {
            "dashboard": str(pipeline.reporter.dashboard_path),
            "summary": str(pipeline.reporter.summary_path),
            "latest_checkpoint": pipeline.latest_checkpoint_path,
            "best_checkpoint": pipeline.best_checkpoint_path,
        }
    )


if __name__ == "__main__":
    main()
