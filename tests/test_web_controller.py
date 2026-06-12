from pathlib import Path
import json

from aigobang.agent import PolicyValueNet
from aigobang.tools.web_app import HTML, WebGameController
from aigobang.train.checkpoint import save_checkpoint
from aigobang.train.replay_buffer import ReplayBuffer
from aigobang.train.reporting import TrainingReporter
from aigobang.train.trainer import Trainer


def write_summary(base: Path, checkpoint_path: Path) -> None:
    payload = {
        "history": [{"iteration": 1, "total_loss": 1.0, "eval_win_rate": 0.5, "self_play_examples": 32}],
        "latest": {"iteration": 1, "total_loss": 1.0, "eval_win_rate": 0.5, "self_play_examples": 32},
        "runtime": {
            "latest_checkpoint": str(checkpoint_path),
            "best_checkpoint": str(checkpoint_path),
            "checkpoints": [{"label": "best", "path": str(checkpoint_path), "iteration": 1}],
            "checkpoint_policy": {"max_iteration_checkpoints": 8, "keep_every_nth_checkpoint": 10},
            "checkpoint_battles": {"matches": [], "standings": [{"label": "best", "elo": 1000.0, "score": 0.0, "wins": 0, "losses": 0, "draws": 0}], "skipped": [], "games_per_pair": 2},
        },
    }
    (base / "summary.json").write_text(json.dumps(payload), encoding="utf-8")


def test_web_controller_can_load_best_and_switch_side(tmp_path: Path) -> None:
    dashboard_dir = tmp_path / "dash"
    dashboard_dir.mkdir(parents=True)
    checkpoint_path = dashboard_dir / "best.pt"
    network = PolicyValueNet(board_size=9, channels=8, num_res_blocks=1)
    best_model = PolicyValueNet(board_size=9, channels=8, num_res_blocks=1)
    trainer = Trainer(network, learning_rate=1e-3, weight_decay=1e-4)
    buffer = ReplayBuffer(8)
    save_checkpoint(
        checkpoint_path,
        iteration=1,
        config={"board_size": 9, "win_length": 5, "enable_forbidden_moves": False, "model": {"channels": 8, "num_res_blocks": 1}},
        network=network,
        best_model=best_model,
        trainer=trainer,
        buffer=buffer,
        history=[],
    )
    write_summary(dashboard_dir, checkpoint_path)

    controller = WebGameController(board_size=9, forbidden_moves=False, opponent="random", dashboard_dir=str(dashboard_dir))
    controller.mcts_config.num_simulations = 0
    response = controller.load_best_checkpoint()
    assert response["ok"] is True
    play_response = controller.play_checkpoint(str(checkpoint_path), opponent="random", human_side="white")
    assert play_response["ok"] is True
    state = controller.state()
    assert state["human_side"] == "white"
    assert state["current_player"] == -1
    assert state["current_checkpoint_path"] == str(checkpoint_path)
    assert state["current_checkpoint_label"] == checkpoint_path.name


def test_web_controller_exposes_forbidden_reason_map_and_heatmap() -> None:
    controller = WebGameController(board_size=6, forbidden_moves=True, opponent="random")
    controller.mcts_config.num_simulations = 0
    board = controller.board
    row = 2
    for col in range(0, 5):
        board.grid[row, col] = board.BLACK
    board.current_player = board.BLACK
    forbidden_action = board.coord_to_action(row, 5)
    assert board.illegal_action_reason(forbidden_action) == "overline"

    controller = WebGameController(board_size=5, forbidden_moves=False, opponent="random")
    controller.mcts_config.num_simulations = 0
    state = controller.state()
    assert state["recommendations"]["visit"]["action"] is not None
    assert state["recommendations"]["policy"]["action"] is not None
    assert len(state["heatmaps"]["visit"]) == len(state["board"]["legal_actions"])
    assert len(state["heatmaps"]["policy"]) == len(state["board"]["legal_actions"])
    assert "current_checkpoint_label" in state


def test_web_ui_template_exposes_replay_tooltip_and_persistent_filters() -> None:
    assert 'id="replayMoveTooltip"' in HTML
    assert "aigobang.battleSearch" in HTML
    assert "aigobang.battleHighlightedOnly" in HTML
    assert 'id="ruleForbiddenExamplesToggle"' in HTML
    assert "Renju forbidden examples for black" in HTML
    assert "rule-example-card" in HTML
    assert "mini-board" in HTML
    assert "查看落子后" in HTML
    assert "rule-example-board after mini-board is-hidden" in HTML
    assert "rule-example-hover" in HTML
    assert "mini-cell black inspectable" in HTML
    assert "highlighted-horizontal" in HTML
    assert "highlighted-vertical" in HTML
    assert "highlighted-center" in HTML
    assert "hover-horizontal" in HTML
    assert "hover-vertical" in HTML
    assert "hover-center" in HTML
    assert "rule-example-hover-badge" in HTML
    assert "rule-example-hover-text" in HTML
    assert "→ 横向来源" in HTML
    assert "↓ 纵向来源" in HTML
    assert "◎ 中心触发" in HTML
    assert "hover: trigger point" in HTML


def test_web_controller_dashboard_cache_refreshes_when_summary_changes(tmp_path: Path) -> None:
    dashboard_dir = tmp_path / "dash"
    dashboard_dir.mkdir(parents=True)
    checkpoint_path = dashboard_dir / "best.pt"
    network = PolicyValueNet(board_size=9, channels=8, num_res_blocks=1)
    best_model = PolicyValueNet(board_size=9, channels=8, num_res_blocks=1)
    trainer = Trainer(network, learning_rate=1e-3, weight_decay=1e-4)
    buffer = ReplayBuffer(8)
    save_checkpoint(
        checkpoint_path,
        iteration=1,
        config={"board_size": 9, "win_length": 5, "enable_forbidden_moves": False, "model": {"channels": 8, "num_res_blocks": 1}},
        network=network,
        best_model=best_model,
        trainer=trainer,
        buffer=buffer,
        history=[],
    )
    write_summary(dashboard_dir, checkpoint_path)

    controller = WebGameController(board_size=9, forbidden_moves=False, opponent="random", dashboard_dir=str(dashboard_dir))
    first = controller.dashboard()
    assert first["latest"]["iteration"] == 1

    payload = json.loads((dashboard_dir / "summary.json").read_text(encoding="utf-8"))
    payload["latest"]["iteration"] = 2
    payload["history"].append({"iteration": 2, "total_loss": 0.8, "eval_win_rate": 0.6, "self_play_examples": 40})
    (dashboard_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    second = controller.dashboard()
    assert second["latest"]["iteration"] == 2
    assert second["history"][-1]["iteration"] == 2


def test_web_controller_reconstructs_history_from_compact_summary(tmp_path: Path) -> None:
    dashboard_dir = tmp_path / "dash"
    dashboard_dir.mkdir(parents=True)
    reporter = TrainingReporter(dashboard_dir, summary_snapshot_interval=2)
    history = [
        {"iteration": 1, "total_loss": 1.0, "eval_win_rate": 0.5, "self_play_examples": 32},
        {"iteration": 2, "total_loss": 0.9, "eval_win_rate": 0.55, "self_play_examples": 36},
        {"iteration": 3, "total_loss": 0.8, "eval_win_rate": 0.6, "self_play_examples": 40},
    ]
    reporter.write(history[:2], {"board_size": 9}, {"latest_checkpoint": "latest.pt"})
    reporter.write(history, {"board_size": 9}, {"latest_checkpoint": "latest.pt"})

    controller = WebGameController(board_size=9, forbidden_moves=False, opponent="random", dashboard_dir=str(dashboard_dir))
    payload = controller.dashboard()

    assert payload["latest"]["iteration"] == 3
    assert [item["iteration"] for item in payload["history"]] == [1, 2, 3]
