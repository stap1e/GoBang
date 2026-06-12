from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import yaml

from aigobang.agent import MCTSConfig, PolicyValueNet
from aigobang.env import RuleConfig

from .evaluator import evaluate_models
from .replay_buffer import ReplayBuffer
from .self_play import generate_self_play_game
from .trainer import Trainer


class TrainingPipeline:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.rule_config = RuleConfig(
            board_size=config["board_size"],
            win_length=config["win_length"],
            enable_forbidden_moves=config["enable_forbidden_moves"],
        )
        self.mcts_config = MCTSConfig(**config["mcts"])
        self.device = config["training"].get("device", "cpu")
        self.network = PolicyValueNet(
            board_size=self.rule_config.board_size,
            channels=config["model"]["channels"],
            num_res_blocks=config["model"]["num_res_blocks"],
        ).to(self.device)
        self.best_model = deepcopy(self.network)
        self.buffer = ReplayBuffer(config["training"]["replay_buffer_size"])
        self.trainer = Trainer(
            self.network,
            learning_rate=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
            device=self.device,
        )

    def run_iteration(self, iteration: int) -> dict[str, float]:
        for _ in range(self.config["training"]["self_play_games_per_iteration"]):
            games = generate_self_play_game(self.best_model, self.rule_config, self.mcts_config, device=self.device)
            self.buffer.extend(games)

        metrics = self.trainer.train_steps(
            self.buffer,
            batch_size=self.config["training"]["batch_size"],
            steps=self.config["training"]["train_steps_per_iteration"],
        )
        win_rate = evaluate_models(
            challenger=self.network,
            incumbent=self.best_model,
            rule_config=self.rule_config,
            mcts_config=self.mcts_config,
            games=self.config["training"]["eval_games"],
            device=self.device,
        )
        metrics["eval_win_rate"] = win_rate
        if win_rate >= self.config["training"]["promotion_win_rate"]:
            self.best_model = deepcopy(self.network)
            metrics["promoted"] = 1.0
        else:
            metrics["promoted"] = 0.0
        metrics["iteration"] = float(iteration)
        metrics["buffer_size"] = float(len(self.buffer))
        return metrics


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-play training pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--iterations", type=int, default=1)
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = TrainingPipeline(config)
    for iteration in range(1, args.iterations + 1):
        metrics = pipeline.run_iteration(iteration)
        print({key: round(value, 4) for key, value in metrics.items()})


if __name__ == "__main__":
    main()
