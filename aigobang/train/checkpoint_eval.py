from __future__ import annotations

from pathlib import Path

import torch

from aigobang.agent import MCTSConfig, PolicyValueNet
from aigobang.env import RuleConfig

from .evaluator import CheckpointBattleSummary, evaluate_models_detailed

DEFAULT_ELO = 1000.0
ELO_K_FACTOR = 32.0


def load_model_bundle_from_checkpoint(path: str | Path, device: str = "cpu") -> dict:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = payload.get("config", {})
    model_cfg = config.get("model", {})
    model = PolicyValueNet(
        board_size=config.get("board_size", 9),
        channels=model_cfg.get("channels", 64),
        num_res_blocks=model_cfg.get("num_res_blocks", 4),
    ).to(device)
    model.load_state_dict(payload.get("best_model_state") or payload["network_state"])
    rule_config = RuleConfig(
        board_size=config.get("board_size", 9),
        win_length=config.get("win_length", 5),
        enable_forbidden_moves=config.get("enable_forbidden_moves", False),
        forbidden_player=config.get("forbidden_player", 1),
    )
    return {
        "label": checkpoint_path.stem,
        "path": str(checkpoint_path),
        "model": model,
        "config": config,
        "rule_config": rule_config,
    }


def evaluate_checkpoint_round_robin(
    checkpoint_paths: list[str],
    *,
    games_per_pair: int,
    device: str = "cpu",
    mcts_config: MCTSConfig | None = None,
) -> dict:
    bundles = [load_model_bundle_from_checkpoint(path, device=device) for path in checkpoint_paths]
    matches: list[dict] = []
    skipped: list[dict] = []
    standings: dict[str, dict[str, int | float | str]] = {
        bundle["path"]: {
            "label": bundle["label"],
            "path": bundle["path"],
            "score": 0.0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "games": 0,
            "elo": DEFAULT_ELO,
            "elo_history": [{"step": 0, "elo": DEFAULT_ELO, "opponent": None, "delta": 0.0}],
        }
        for bundle in bundles
    }
    match_step = 0

    for index, challenger in enumerate(bundles):
        for incumbent in bundles[index + 1 :]:
            rule_a: RuleConfig = challenger["rule_config"]
            rule_b: RuleConfig = incumbent["rule_config"]
            if (
                rule_a.board_size != rule_b.board_size
                or rule_a.win_length != rule_b.win_length
                or rule_a.enable_forbidden_moves != rule_b.enable_forbidden_moves
                or rule_a.forbidden_player != rule_b.forbidden_player
            ):
                skipped.append(
                    {
                        "challenger": challenger["label"],
                        "incumbent": incumbent["label"],
                        "reason": "incompatible_rules",
                    }
                )
                continue

            config = mcts_config or MCTSConfig(**challenger["config"].get("mcts", {}))
            summary = evaluate_models_detailed(
                challenger=challenger["model"],
                incumbent=incumbent["model"],
                rule_config=rule_a,
                mcts_config=config,
                games=games_per_pair,
                device=device,
                record_games=True,
                challenger_name=challenger["label"],
                incumbent_name=incumbent["label"],
            )
            challenger_row = standings[challenger["path"]]
            incumbent_row = standings[incumbent["path"]]
            challenger_before = float(challenger_row["elo"])
            incumbent_before = float(incumbent_row["elo"])
            challenger_after, incumbent_after = _update_elo_pair(
                challenger_before,
                incumbent_before,
                summary.challenger_wins,
                summary.incumbent_wins,
                summary.draws,
                games_per_pair,
            )
            match_step += 1
            challenger_delta = challenger_after - challenger_before
            incumbent_delta = incumbent_after - incumbent_before
            matches.append(
                {
                    "match_id": f"match_{match_step:03d}",
                    "step": match_step,
                    "challenger": challenger["label"],
                    "challenger_path": challenger["path"],
                    "incumbent": incumbent["label"],
                    "incumbent_path": incumbent["path"],
                    "summary": summary.to_dict(),
                    "challenger_elo_before": challenger_before,
                    "challenger_elo_after": challenger_after,
                    "challenger_elo_delta": challenger_delta,
                    "incumbent_elo_before": incumbent_before,
                    "incumbent_elo_after": incumbent_after,
                    "incumbent_elo_delta": incumbent_delta,
                }
            )

            challenger_score = summary.challenger_wins + summary.draws * 0.5
            incumbent_score = summary.incumbent_wins + summary.draws * 0.5
            challenger_row["score"] = float(challenger_row["score"]) + challenger_score
            incumbent_row["score"] = float(incumbent_row["score"]) + incumbent_score
            challenger_row["wins"] = int(challenger_row["wins"]) + summary.challenger_wins
            incumbent_row["wins"] = int(incumbent_row["wins"]) + summary.incumbent_wins
            challenger_row["losses"] = int(challenger_row["losses"]) + summary.incumbent_wins
            incumbent_row["losses"] = int(incumbent_row["losses"]) + summary.challenger_wins
            challenger_row["draws"] = int(challenger_row["draws"]) + summary.draws
            incumbent_row["draws"] = int(incumbent_row["draws"]) + summary.draws
            challenger_row["games"] = int(challenger_row["games"]) + games_per_pair
            incumbent_row["games"] = int(incumbent_row["games"]) + games_per_pair
            challenger_row["elo"] = challenger_after
            incumbent_row["elo"] = incumbent_after
            challenger_row["elo_history"].append(
                {
                    "step": match_step,
                    "elo": challenger_after,
                    "opponent": incumbent["label"],
                    "delta": challenger_delta,
                    "match_id": f"match_{match_step:03d}",
                }
            )
            incumbent_row["elo_history"].append(
                {
                    "step": match_step,
                    "elo": incumbent_after,
                    "opponent": challenger["label"],
                    "delta": incumbent_delta,
                    "match_id": f"match_{match_step:03d}",
                }
            )

    ordered_standings = sorted(
        standings.values(),
        key=lambda item: (float(item["elo"]), float(item["score"]), int(item["wins"]), -int(item["losses"])),
        reverse=True,
    )
    return CheckpointBattleSummary(
        matches=matches,
        standings=ordered_standings,
        skipped=skipped,
        games_per_pair=games_per_pair,
    ).to_dict()


def _update_elo_pair(
    challenger_elo: float,
    incumbent_elo: float,
    challenger_wins: int,
    incumbent_wins: int,
    draws: int,
    games: int,
) -> tuple[float, float]:
    if games <= 0:
        return challenger_elo, incumbent_elo
    actual_challenger = (challenger_wins + 0.5 * draws) / games
    actual_incumbent = 1.0 - actual_challenger
    expected_challenger = 1.0 / (1.0 + 10.0 ** ((incumbent_elo - challenger_elo) / 400.0))
    expected_incumbent = 1.0 - expected_challenger
    scale = ELO_K_FACTOR * games
    challenger_elo += scale * (actual_challenger - expected_challenger)
    incumbent_elo += scale * (actual_incumbent - expected_incumbent)
    return challenger_elo, incumbent_elo
