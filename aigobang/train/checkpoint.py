from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from aigobang.agent import PolicyValueNet
from aigobang.env import RuleConfig

from .replay_buffer import ReplayBuffer
from .trainer import Trainer


@dataclass(slots=True)
class LoadedCheckpointModel:
    model: PolicyValueNet
    rule_config: RuleConfig
    config: dict[str, Any]
    path: Path
    iteration: int
    state_key: str


def save_checkpoint(
    path: str | Path,
    *,
    iteration: int,
    config: dict,
    network: torch.nn.Module,
    best_model: torch.nn.Module,
    trainer: Trainer,
    buffer: ReplayBuffer,
    history: list[dict],
) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "iteration": iteration,
        "config": config,
        "network_state": network.state_dict(),
        "best_model_state": best_model.state_dict(),
        "trainer_state": trainer.state_dict(),
        "buffer_state": buffer.state_dict(),
        "history": history,
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    *,
    network: torch.nn.Module,
    best_model: torch.nn.Module,
    trainer: Trainer,
    buffer: ReplayBuffer,
    device: str = "cpu",
) -> dict:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    network.load_state_dict(payload["network_state"])
    best_model.load_state_dict(payload["best_model_state"])
    trainer.load_state_dict(payload.get("trainer_state", {}))
    buffer.load_state_dict(payload.get("buffer_state", {}))
    return {
        "iteration": int(payload.get("iteration", 0)),
        "history": list(payload.get("history", [])),
        "config": payload.get("config", {}),
        "path": str(checkpoint_path),
    }


def load_model_from_checkpoint(path: str | Path, *, device: str = "cpu", use_best: bool = True) -> LoadedCheckpointModel:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = dict(payload.get("config", {}))
    model_config = dict(config.get("model", {}))
    board_size = int(config.get("board_size", 9))

    model = PolicyValueNet(
        board_size=board_size,
        channels=int(model_config.get("channels", 64)),
        num_res_blocks=int(model_config.get("num_res_blocks", 4)),
    ).to(device)
    state_key = "best_model_state" if use_best and payload.get("best_model_state") is not None else "network_state"
    model.load_state_dict(payload[state_key])
    model.eval()

    rule_config = RuleConfig(
        board_size=board_size,
        win_length=int(config.get("win_length", 5)),
        enable_forbidden_moves=bool(config.get("enable_forbidden_moves", False)),
        forbidden_player=int(config.get("forbidden_player", 1)),
    )
    return LoadedCheckpointModel(
        model=model,
        rule_config=rule_config,
        config=config,
        path=checkpoint_path,
        iteration=int(payload.get("iteration", 0)),
        state_key=state_key,
    )
