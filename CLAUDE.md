# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AiGobang is a Python 3.10+ Gomoku reinforcement-learning project using an AlphaZero-style self-play loop. The main layers are:

- `aigobang.env`: board state, rule configuration, forbidden-move analysis, win/draw detection, and neural-network input encoding.
- `aigobang.agent`: PyTorch policy-value network, MCTS search, and player adapters.
- `aigobang.train`: self-play generation, replay buffer, checkpointing, training/evaluation loop, reporting, and pipeline entry point.
- `aigobang.tools`: terminal play and Web UI for playing against random, MCTS, or checkpoint-backed opponents.

## Setup and Commands

Install for local development:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Run all tests:

```bash
pytest
```

If the package has not been installed into the active environment, run tests with the repository on `PYTHONPATH`:

```bash
PYTHONPATH=/home/hongyu/AiGobang pytest
```

Run a single test file or test:

```bash
pytest tests/test_board.py
pytest tests/test_checkpoint.py::test_load_model_from_checkpoint_returns_inference_model_and_rules
```

Run training with the default config:

```bash
python -m aigobang.train.pipeline --config configs/default.yaml --iterations 1
```

Resume training from the latest checkpoint:

```bash
python -m aigobang.train.pipeline --config configs/default.yaml --iterations 10 --resume-from outputs/default_run/checkpoints/latest.pt
```

Play locally in the terminal:

```bash
python -m aigobang.tools.play_cli --size 9 --opponent random
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/best.pt --human-side black --mcts-simulations 64
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/latest.pt --human-side white --mcts-simulations 32
```

Run the Web UI:

```bash
python -m aigobang.tools.web_app --dashboard-dir outputs/default_run --checkpoint outputs/default_run/checkpoints/best.pt
```

Build a package distribution if needed:

```bash
python -m build
```

There is no configured lint/format tool in `pyproject.toml`.

## Architecture Notes

### Environment and state representation

`Board` in `aigobang/env/board.py` owns game state: a NumPy `int8` grid, current player (`1` for black, `-1` for white), last move, and move count. Actions are flattened board indices; use `coord_to_action()` and `action_to_coord()` instead of duplicating index math.

`apply_action()` mutates the board and returns `GameResult`. On non-terminal moves it flips `current_player`; on terminal wins/draws it does not flip. Code that evaluates terminal states should account for this convention.

`encode_board()` returns a `(4, size, size)` float32 tensor from the current player's perspective: current stones, opponent stones, last move, and a player plane (`1.0` for black-to-move, `0.0` for white-to-move). Tests rely on this perspective-based encoding.

Forbidden-move rules are controlled by `RuleConfig.enable_forbidden_moves` and `forbidden_player`; current checks cover black overline, double-three, and double-four.

### Network, MCTS, and checkpoint loading

`PolicyValueNet` takes the 4-plane encoded board and returns policy logits over the flat action space plus a scalar tanh value. MCTS masks illegal actions after softmax, so network code does not need to know the legal-action mask.

`MCTSRunner.search()` clones the board for simulations, expands legal actions with network priors, backpropagates values with alternating signs, and returns normalized visit probabilities. Use `MCTSRunner.analyze()` when callers need heatmaps/root value for UI display.

`aigobang/train/checkpoint.py` has two loading paths: `load_checkpoint()` restores full training state for resume, while `load_model_from_checkpoint()` reconstructs an inference model plus `RuleConfig` for CLI/Web play. Prefer the latter when loading trained weights for local battles.

### Training flow

`TrainingPipeline` in `aigobang/train/pipeline.py` loads YAML config, creates the rule config, MCTS config, current network, best-model copy, replay buffer, trainer, and reporter.

Each iteration:

1. Generate self-play games using `best_model`.
2. Add augmented examples to the replay buffer.
3. Train the current network for configured steps.
4. Evaluate current network against `best_model` with alternating colors.
5. Promote current network to best model if it reaches `promotion_win_rate`.
6. Save checkpoints and refresh metrics/dashboard artifacts.

Training outputs default to `outputs/default_run/`. `checkpoints/latest.pt` is the latest training state; `checkpoints/best.pt` is the best promoted model intended for local play.

### Configuration

`configs/default.yaml` controls board/rule settings, model size, MCTS parameters, training/evaluation counts, checkpoint cadence, checkpoint cleanup, and output paths. The README recommends starting with 9x9 boards for fast iteration before scaling to larger boards.
