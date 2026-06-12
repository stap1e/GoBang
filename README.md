# AiGobang

A starter Gomoku reinforcement learning project based on self-play.

## Overview

This repository provides a minimal but structured scaffold for training a Gomoku agent with an AlphaZero-style loop:

- Gomoku environment and rule configuration
- State encoder for neural network input
- Policy-value network in PyTorch
- MCTS search and self-play data generation
- Replay buffer, trainer, evaluator, and pipeline entry point
- CLI tool for simple local play

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m aigobang.train.pipeline --config configs/default.yaml --iterations 1
python -m aigobang.tools.play_cli --size 9
```

## Project Layout

```text
aigobang/
  env/      Board, rules, state encoder
  agent/    Network, MCTS, players
  train/    Self-play, buffer, training, evaluation, pipeline
  tools/    CLI utilities
configs/    YAML configuration
tests/      Basic correctness tests
```

## Notes

- The current scaffold focuses on architecture and a minimal training loop.
- Forbidden-move rules are left as an extension point and are disabled by default.
- Start from a 9x9 board for fast iteration before scaling to 15x15.
