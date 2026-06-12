# AiGobang

A Gomoku reinforcement learning project scaffold based on self-play.

## Features

- AlphaZero-style self-play training loop
- Policy-value network and MCTS search
- Checkpoint save and resume support
- Training metrics, summary JSON, and static HTML dashboard
- Forbidden-move rules for black: overline, double-three, double-four
- CLI play tool and local Web UI that can load trained checkpoints

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
python -m aigobang.train.pipeline --config configs/default.yaml --iterations 3
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/best.pt --human-side black
```

If a short run has not promoted a best checkpoint yet, load the latest checkpoint instead:

```bash
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/latest.pt --mcts-simulations 32
```

## Training Outputs

Training writes artifacts into `outputs/default_run/` by default:

- `metrics.jsonl`: per-iteration metrics
- `summary.json`: full history and runtime metadata
- `dashboard.html`: static dashboard for quick review
- `checkpoints/latest.pt`: latest training state
- `checkpoints/best.pt`: best promoted model for local play

## Resume Training

```bash
python -m aigobang.train.pipeline \
  --config configs/default.yaml \
  --iterations 10 \
  --resume-from outputs/default_run/checkpoints/latest.pt
```

## Local Play

Play against a trained checkpoint in the terminal:

```bash
python -m aigobang.tools.play_cli \
  --checkpoint outputs/default_run/checkpoints/best.pt \
  --human-side black \
  --mcts-simulations 64
```

Other useful terminal options:

```bash
python -m aigobang.tools.play_cli --size 9 --opponent random
python -m aigobang.tools.play_cli --size 9 --forbidden-moves
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/latest.pt --human-side white
```

## Web UI

```bash
python -m aigobang.tools.web_app \
  --port 8000 \
  --dashboard-dir outputs/default_run \
  --checkpoint outputs/default_run/checkpoints/best.pt
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Tests

```bash
pytest
pytest tests/test_checkpoint.py
pytest tests/test_play_cli.py
```

## Notes

- Forbidden-move rules are applied only to black when enabled.
- The rule implementation is designed for extensibility and local play, but still leaves room for future Renju-specific refinements.
- Start from a 9x9 board for fast iteration before scaling to larger boards.
