# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AiGobang is a Python 3.10+ Gomoku reinforcement-learning scaffold using an AlphaZero-style self-play loop. The codebase is intentionally small and organized around three layers:

- `aigobang.env`: board state, rule configuration, win/draw detection, and neural-network input encoding.
- `aigobang.agent`: PyTorch policy-value network, MCTS search, and player adapters.
- `aigobang.train`: self-play data generation, replay buffer, training/evaluation loop, and CLI pipeline entry point.

Forbidden-move rules are an extension point: `RuleConfig.enable_forbidden_moves` exists, but `Board.is_action_legal()` currently only checks bounds/occupancy even when it is enabled.

## Setup and Commands

Install for local development:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Run tests:

```bash
pytest
```

Run a single test file or test:

```bash
pytest tests/test_board.py
pytest tests/test_board.py::test_illegal_move_raises
```

Run the training pipeline with the default config:

```bash
python -m aigobang.train.pipeline --config configs/default.yaml --iterations 1
```

Run the terminal play CLI:

```bash
python -m aigobang.tools.play_cli --size 9
python -m aigobang.tools.play_cli --size 9 --opponent random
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

### Network and MCTS interaction

`PolicyValueNet` takes the 4-plane encoded board and returns policy logits of shape `board_size * board_size` plus a scalar tanh value. MCTS masks illegal actions after softmax, so network code does not need to know the legal-action mask.

`MCTSRunner.search()` clones the board for simulations, expands legal actions with network priors, backpropagates values with alternating signs, and returns normalized visit probabilities over the flat action space. Self-play calls it with Dirichlet noise; evaluation and CLI play do not.

### Training flow

`TrainingPipeline` in `aigobang/train/pipeline.py` loads YAML config, creates the rule config, MCTS config, current network, best-model copy, replay buffer, and trainer.

Each iteration:

1. Generate self-play games using `best_model`.
2. Add augmented examples to the replay buffer.
3. Train the current network for configured steps.
4. Evaluate current network against `best_model` with alternating colors.
5. Promote current network to best model if it reaches `promotion_win_rate`.

Self-play examples are augmented by the 8 dihedral board symmetries in `aigobang/train/self_play.py`.

### Configuration

`configs/default.yaml` controls board/rule settings, model size, MCTS parameters, and training/evaluation counts. The README recommends starting with 9x9 boards for fast iteration before scaling to 15x15.
