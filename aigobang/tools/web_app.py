from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from aigobang.agent import MCTSConfig, MCTSRunner, PolicyValueNet, RandomPlayer
from aigobang.env import Board, RuleConfig
from aigobang.train.checkpoint import load_model_from_checkpoint


HTML = """<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <title>AiGobang Web UI</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
    .layout { display: grid; grid-template-columns: 340px 1fr 440px; gap: 16px; padding: 16px; }
    .panel { background: #111827; border: 1px solid #334155; border-radius: 12px; padding: 16px; }
    h1, h2, h3 { margin-top: 0; }
    .board { display: grid; gap: 4px; background: #1e293b; padding: 8px; border-radius: 12px; }
    .cell { width: 42px; height: 42px; border: none; border-radius: 8px; background: #f8fafc; cursor: pointer; font-size: 20px; transition: transform 0.08s ease; }
    .cell:hover { transform: scale(1.03); }
    .cell.black { background: #111827; color: white; }
    .cell.white { background: #e2e8f0; color: #111827; }
    .cell.legal { box-shadow: inset 0 0 0 2px #38bdf8; }
    .cell.illegal { opacity: 0.6; box-shadow: inset 0 0 0 2px #ef4444; }
    .cell.recommended { box-shadow: inset 0 0 0 2px #f59e0b, 0 0 10px rgba(245, 158, 11, 0.5); }
    .controls label { display: block; margin-bottom: 12px; }
    .controls select, .controls input, .controls button { width: 100%; padding: 8px; margin-top: 6px; border-radius: 8px; border: 1px solid #475569; background: #020617; color: #e2e8f0; }
    .status { margin: 12px 0; padding: 10px; border-radius: 8px; background: #0b1220; }
    .legend { display: flex; gap: 8px; margin-top: 8px; font-size: 14px; color: #94a3b8; }
    .metric { padding: 10px 0; border-bottom: 1px solid #1e293b; }
    canvas { width: 100%; height: 220px; background: #020617; border-radius: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border-bottom: 1px solid #1e293b; padding: 8px 6px; text-align: left; }
    .actions { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .small { font-size: 12px; color: #94a3b8; margin-top: 8px; }
    .selected-row { background: rgba(56, 189, 248, 0.14); }
  </style>
</head>
<body>
  <div class=\"layout\">
    <div class=\"panel controls\">
      <h1>AiGobang</h1>
      <label>Board Size
        <input id=\"size\" type=\"number\" min=\"5\" max=\"19\" value=\"9\">
      </label>
      <label>Opponent
        <select id=\"opponent\">
          <option value=\"mcts\">MCTS</option>
          <option value=\"random\">Random</option>
        </select>
      </label>
      <label>Forbidden Moves For Black
        <select id=\"forbidden\">
          <option value=\"false\">Disabled</option>
          <option value=\"true\">Enabled</option>
        </select>
      </label>
      <label>Human Side
        <select id=\"humanSide\">
          <option value=\"black\">Black</option>
          <option value=\"white\">White</option>
        </select>
      </label>
      <label>Heatmap View
        <select id=\"heatmapView\">
          <option value=\"visit\">MCTS Visit</option>
          <option value=\"policy\">Policy Prior</option>
        </select>
      </label>
      <div class=\"actions\">
        <button id=\"newGame\">New Game</button>
        <button id=\"loadBest\">Load Best Model</button>
      </div>
      <div id=\"status\" class=\"status\">Loading...</div>
      <div id=\"hint\" class=\"small\">Forbidden reason will appear here.</div>
      <div id=\"recommendation\" class=\"small\">AI recommendation will appear here.</div>
      <div id=\"modelInfo\" class=\"small\">Current checkpoint and heatmap mode will appear here.</div>
      <div class=\"legend\">Blue shading = MCTS heatmap, gold outline = best move</div>
    </div>
    <div class=\"panel\">
      <h2>Play</h2>
      <div id=\"board\" class=\"board\"></div>
    </div>
    <div class=\"panel\">
      <h2>Training Panel</h2>
      <div id=\"metrics\"></div>
      <h3>Checkpoint Selector</h3>
      <select id=\"checkpointSelect\"></select>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"playSelected\">Play Selected</button>
        <button id=\"refreshDashboard\">Refresh Panel</button>
      </div>
      <canvas id=\"chart\" width=\"380\" height=\"220\"></canvas>
      <h3>Checkpoint Standings</h3>
      <table>
        <thead>
          <tr><th>Name</th><th>Elo</th><th>Score</th><th>W-L-D</th></tr>
        </thead>
        <tbody id=\"standings\"></tbody>
      </table>
      <h3>Elo History</h3>
      <canvas id=\"eloChart\" width=\"380\" height=\"220\"></canvas>
      <h3>Battle Matches</h3>
      <table>
        <thead>
          <tr><th>Match</th><th>WinRate</th><th>Elo</th></tr>
        </thead>
        <tbody id=\"battleMatches\"></tbody>
      </table>
      <h3>Replay</h3>
      <div id=\"replayMeta\" class=\"small\">Click a battle row to load replay.</div>
      <label>Replay Game
        <select id=\"replayGameSelect\"></select>
      </label>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"replayPrev\">Prev Move</button>
        <button id=\"replayNext\">Next Move</button>
      </div>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"replayAutoPlay\">Auto Play</button>
        <button id=\"replayPause\">Pause</button>
      </div>
      <div id=\"replayBoard\" class=\"board\" style=\"margin-top: 8px;\"></div>
      <h3>Recent History</h3>
      <table>
        <thead>
          <tr><th>Iter</th><th>WinRate</th><th>Samples</th><th>Loss</th></tr>
        </thead>
        <tbody id=\"history\"></tbody>
      </table>
    </div>
  </div>
  <script>
    let current = null;
    let dashboardPayload = null;
    let replayState = {match: null, game: null, moveIndex: 0};
    async function request(path, options = {}) {
      const response = await fetch(path, {
        headers: {'Content-Type': 'application/json'},
        ...options,
      });
      return response.json();
    }
    function symbol(value) {
      if (value === 1) return 'X';
      if (value === -1) return 'O';
      return '';
    }
    function currentHeatmapMode() {
      return document.getElementById('heatmapView').value;
    }
    function setStatus(text) {
      document.getElementById('status').textContent = text;
    }
    function setHint(text) {
      document.getElementById('hint').textContent = text || 'Forbidden reason will appear here.';
    }
    function setRecommendation(text) {
      document.getElementById('recommendation').textContent = text || 'AI recommendation will appear here.';
    }
    function updateModelInfo() {
      const mode = currentHeatmapMode();
      const checkpoint = current && current.current_checkpoint_label ? current.current_checkpoint_label : 'scratch';
      document.getElementById('modelInfo').textContent = `checkpoint=${checkpoint} | heatmap=${mode}`;
    }
    async function refreshState() {
      current = await request('/api/state');
      renderBoard(current.board, current.heatmaps || {}, current.recommendations || {});
      setStatus(current.status);
      setHint(current.last_hint || 'Forbidden reason will appear here.');
      document.getElementById('humanSide').value = current.human_side;
      updateModelInfo();
      const mode = currentHeatmapMode();
      const rec = (current.recommendations || {})[mode] || {};
      if (rec.coord) {
        const valueKey = mode === 'visit' ? 'root_value' : 'prior_value';
        setRecommendation(`${mode} move: (${rec.coord[0]}, ${rec.coord[1]}) prob=${Number(rec.prob || 0).toFixed(3)} value=${Number(current[valueKey] || 0).toFixed(3)}`);
      } else {
        setRecommendation('AI recommendation will appear here.');
      }
      await refreshDashboard();
    }
    function renderBoard(board, heatmaps, recommendations) {
      const root = document.getElementById('board');
      root.style.gridTemplateColumns = `repeat(${board.size}, 42px)`;
      const legal = new Set(board.legal_actions);
      const illegalReasons = board.illegal_reasons || {};
      const mode = currentHeatmapMode();
      const heatmap = heatmaps[mode] || {};
      const recommendedAction = recommendations[mode] ? recommendations[mode].action : null;
      const values = Object.values(heatmap).map(Number);
      const maxHeat = values.length ? Math.max(...values) : 0;
      root.innerHTML = '';
      board.grid.forEach((row, rowIndex) => {
        row.forEach((cell, colIndex) => {
          const button = document.createElement('button');
          const action = rowIndex * board.size + colIndex;
          button.className = 'cell';
          if (cell === 1) button.classList.add('black');
          if (cell === -1) button.classList.add('white');
          if (cell === 0 && legal.has(action) && !current.terminated) button.classList.add('legal');
          if (cell === 0 && illegalReasons[String(action)]) button.classList.add('illegal');
          if (action === recommendedAction && cell === 0) button.classList.add('recommended');
          if (cell === 0 && heatmap[String(action)] !== undefined && maxHeat > 0) {
            const alpha = Math.max(0.08, Number(heatmap[String(action)]) / maxHeat * 0.75);
            const color = mode === 'visit' ? '56, 189, 248' : '168, 85, 247';
            button.style.backgroundColor = `rgba(${color}, ${alpha})`;
          }
          button.textContent = symbol(cell);
          const tooltipParts = [];
          if (heatmaps.visit && heatmaps.visit[String(action)] !== undefined) tooltipParts.push(`visit=${Number(heatmaps.visit[String(action)]).toFixed(3)}`);
          if (heatmaps.policy && heatmaps.policy[String(action)] !== undefined) tooltipParts.push(`prior=${Number(heatmaps.policy[String(action)]).toFixed(3)}`);
          if (illegalReasons[String(action)]) tooltipParts.push(`forbidden=${illegalReasons[String(action)]}`);
          button.title = tooltipParts.join(' | ');
          button.disabled = cell !== 0 || current.terminated || !legal.has(action);
          button.onmouseenter = () => setHint(illegalReasons[String(action)] || current.last_hint || '');
          button.onclick = async () => {
            const response = await request('/api/move', {method: 'POST', body: JSON.stringify({action})});
            if (!response.ok) setStatus(response.error || 'Move rejected');
            await refreshState();
          };
          root.appendChild(button);
        });
      });
    }
    async function refreshDashboard() {
      const payload = await request('/api/dashboard');
      dashboardPayload = payload;
      const latest = payload.latest;
      const metrics = document.getElementById('metrics');
      const checkpoints = (payload.runtime && payload.runtime.checkpoints) || [];
      const battles = (payload.runtime && payload.runtime.checkpoint_battles) || {standings: [], matches: []};
      document.getElementById('checkpointSelect').innerHTML = checkpoints.length
        ? checkpoints.map(item => `<option value=\"${item.path}\">${item.label} (iter ${item.iteration})</option>`).join('')
        : '<option value="">No checkpoints</option>';
      document.getElementById('standings').innerHTML = (battles.standings || []).map(item => `<tr><td>${item.label}</td><td>${Number(item.elo || 0).toFixed(1)}</td><td>${Number(item.score || 0).toFixed(1)}</td><td>${item.wins}-${item.losses}-${item.draws}</td></tr>`).join('');
      document.getElementById('battleMatches').innerHTML = (battles.matches || []).map(item => `<tr data-match-id=\"${item.match_id}\" class=\"battle-row\"><td>${item.challenger} vs ${item.incumbent}</td><td>${Number(item.summary.win_rate || 0).toFixed(3)}</td><td>${Number(item.challenger_elo_delta || 0).toFixed(1)}</td></tr>`).join('');
      drawEloChart(battles.standings || []);
      bindBattleRows(battles.matches || []);
      if (!latest) {
        metrics.innerHTML = '<div class="metric">No training metrics yet.</div>';
        document.getElementById('history').innerHTML = '';
        drawChart([]);
        return;
      }
      metrics.innerHTML = [
        ['Iteration', latest.iteration],
        ['Eval Win Rate', Number(latest.eval_win_rate || 0).toFixed(3)],
        ['Total Loss', Number(latest.total_loss || 0).toFixed(4)],
        ['Self-Play Samples', latest.self_play_examples || 0],
        ['Buffer Size', latest.buffer_size || 0],
        ['Top Elo', battles.standings && battles.standings.length ? Number(battles.standings[0].elo || 0).toFixed(1) : '1000.0'],
      ].map(([k, v]) => `<div class="metric"><strong>${k}</strong><div>${v}</div></div>`).join('');
      const history = (payload.history || []).slice(-10).reverse();
      document.getElementById('history').innerHTML = history.map(item => `<tr><td>${item.iteration}</td><td>${Number(item.eval_win_rate || 0).toFixed(3)}</td><td>${item.self_play_examples || 0}</td><td>${Number(item.total_loss || 0).toFixed(4)}</td></tr>`).join('');
      drawChart(payload.history || []);
    }
    function bindBattleRows(matches) {
      document.querySelectorAll('.battle-row').forEach((row) => {
        row.onclick = () => {
          const match = matches.find((candidate) => candidate.match_id === row.dataset.matchId);
          if (!match || !match.summary || !match.summary.game_records || !match.summary.game_records.length) return;
          replayState = {match, game: match.summary.game_records[0], moveIndex: 0};
          renderReplay();
        };
      });
    }
    function drawChart(history) {
      const canvas = document.getElementById('chart');
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#020617';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      if (history.length < 2) {
        ctx.fillStyle = '#94a3b8';
        ctx.fillText('Run training to populate curves.', 20, 30);
        return;
      }
      const plot = (values, color, maxValue) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        values.forEach((value, index) => {
          const x = 20 + (canvas.width - 40) * index / (values.length - 1);
          const y = canvas.height - 20 - (canvas.height - 40) * value / maxValue;
          if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      };
      const losses = history.map(item => Number(item.total_loss || 0));
      const rates = history.map(item => Number(item.eval_win_rate || 0));
      const samples = history.map(item => Number(item.self_play_examples || 0));
      plot(losses, '#38bdf8', Math.max(...losses, 1e-6));
      plot(rates, '#22c55e', 1);
      plot(samples, '#a78bfa', Math.max(...samples, 1));
      ctx.fillStyle = '#38bdf8'; ctx.fillText('loss', 20, 15);
      ctx.fillStyle = '#22c55e'; ctx.fillText('win rate', 60, 15);
      ctx.fillStyle = '#a78bfa'; ctx.fillText('samples', 130, 15);
    }
    function drawEloChart(standings) {
      const canvas = document.getElementById('eloChart');
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#020617';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      if (!standings.length) {
        ctx.fillStyle = '#94a3b8';
        ctx.fillText('No Elo history yet.', 20, 30);
        return;
      }
      const histories = standings.map((item) => item.elo_history || []);
      const allValues = histories.flat().map((item) => Number(item.elo || 0));
      const minValue = Math.min(...allValues, 1000);
      const maxValue = Math.max(...allValues, 1000);
      const maxStep = Math.max(...histories.map((history) => history.length), 1);
      const colors = ['#38bdf8', '#22c55e', '#f59e0b', '#e879f9', '#ef4444', '#14b8a6'];
      standings.forEach((item, index) => {
        const history = item.elo_history || [];
        if (!history.length) return;
        ctx.strokeStyle = colors[index % colors.length];
        ctx.lineWidth = 2;
        ctx.beginPath();
        history.forEach((point, pointIndex) => {
          const x = 20 + (canvas.width - 40) * (Number(point.step || pointIndex) / Math.max(maxStep - 1, 1));
          const y = canvas.height - 20 - (canvas.height - 40) * ((Number(point.elo || 0) - minValue) / Math.max(maxValue - minValue, 1));
          if (pointIndex === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = colors[index % colors.length];
        ctx.fillText(item.label, 20, 15 + index * 14);
      });
    }
    function renderReplay() {
      const root = document.getElementById('replayBoard');
      const meta = document.getElementById('replayMeta');
      if (!replayState.game) {
        meta.textContent = 'Click a battle row to load replay.';
        root.innerHTML = '';
        return;
      }
      const size = Number(replayState.game.board_size || 9);
      const board = Array.from({length: size}, () => Array(size).fill(0));
      const appliedMoves = replayState.game.moves.slice(0, replayState.moveIndex);
      appliedMoves.forEach((move) => {
        const [row, col] = move.coord;
        board[row][col] = move.stone;
      });
      meta.textContent = `${replayState.match.challenger} vs ${replayState.match.incumbent} | game ${replayState.game.game_index} | move ${replayState.moveIndex}/${replayState.game.moves.length} | winner=${replayState.game.winner_label}`;
      root.style.gridTemplateColumns = `repeat(${size}, 28px)`;
      root.innerHTML = '';
      board.forEach((row) => {
        row.forEach((cell) => {
          const node = document.createElement('button');
          node.className = 'cell';
          node.style.width = '28px';
          node.style.height = '28px';
          node.style.fontSize = '14px';
          if (cell === 1) node.classList.add('black');
          if (cell === -1) node.classList.add('white');
          node.textContent = symbol(cell);
          node.disabled = true;
          root.appendChild(node);
        });
      });
    }
    document.getElementById('newGame').onclick = async () => {
      await request('/api/new-game', {
        method: 'POST',
        body: JSON.stringify({
          size: Number(document.getElementById('size').value),
          opponent: document.getElementById('opponent').value,
          forbidden_moves: document.getElementById('forbidden').value === 'true',
          human_side: document.getElementById('humanSide').value,
        }),
      });
      await refreshState();
    };
    document.getElementById('loadBest').onclick = async () => {
      await request('/api/load-best', {method: 'POST', body: JSON.stringify({})});
      await refreshState();
    };
    document.getElementById('playSelected').onclick = async () => {
      await request('/api/play-checkpoint', {
        method: 'POST',
        body: JSON.stringify({
          path: document.getElementById('checkpointSelect').value,
          opponent: document.getElementById('opponent').value,
          human_side: document.getElementById('humanSide').value,
        }),
      });
      await refreshState();
    };
    document.getElementById('checkpointSelect').onchange = async () => {
      if (!document.getElementById('checkpointSelect').value) return;
      await request('/api/play-checkpoint', {
        method: 'POST',
        body: JSON.stringify({
          path: document.getElementById('checkpointSelect').value,
          opponent: document.getElementById('opponent').value,
          human_side: document.getElementById('humanSide').value,
        }),
      });
      await refreshState();
    };
    document.getElementById('heatmapView').onchange = () => {
      if (current) renderBoard(current.board, current.heatmaps || {}, current.recommendations || {});
      if (current) {
        const mode = currentHeatmapMode();
        const rec = (current.recommendations || {})[mode] || {};
        if (rec.coord) {
          const valueKey = mode === 'visit' ? 'root_value' : 'prior_value';
          setRecommendation(`${mode} move: (${rec.coord[0]}, ${rec.coord[1]}) prob=${Number(rec.prob || 0).toFixed(3)} value=${Number(current[valueKey] || 0).toFixed(3)}`);
        }
      }
      updateModelInfo();
    };
    document.getElementById('replayPrev').onclick = () => {
      if (!replayState.game) return;
      replayState.moveIndex = Math.max(0, replayState.moveIndex - 1);
      renderReplay();
    };
    document.getElementById('replayNext').onclick = () => {
      if (!replayState.game) return;
      replayState.moveIndex = Math.min(replayState.game.moves.length, replayState.moveIndex + 1);
      renderReplay();
    };
    document.getElementById('refreshDashboard').onclick = refreshDashboard;
    refreshState();
  </script>
</body>
</html>
"""


class WebGameController:
    def __init__(self, board_size: int, forbidden_moves: bool, opponent: str, dashboard_dir: str | None = None) -> None:
        self.dashboard_dir = Path(dashboard_dir) if dashboard_dir else None
        self.device = "cpu"
        self.mcts_config = MCTSConfig(num_simulations=96, c_puct=1.5, dirichlet_alpha=0.3, dirichlet_epsilon=0.0, temperature_moves=0)
        self.network = PolicyValueNet(board_size=board_size)
        self.opponent = opponent
        self.human_side = Board.BLACK
        self.rule_config = RuleConfig(board_size=board_size, win_length=5, enable_forbidden_moves=forbidden_moves)
        self.board = Board(self.rule_config)
        self.status = "Black to move"
        self.terminated = False
        self.last_hint = ""
        self.current_checkpoint_path: str | None = None

    def _ensure_network_board_size(self, board_size: int) -> None:
        head = getattr(self.network, "policy_head", None)
        linear = head[-1] if head is not None else None
        output_size = getattr(linear, "out_features", None)
        if output_size == board_size * board_size:
            return
        self.network = PolicyValueNet(board_size=board_size)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        loaded = load_model_from_checkpoint(checkpoint_path, device=self.device, use_best=True)
        self.network = loaded.model
        self.rule_config = loaded.rule_config
        self.board = Board(self.rule_config)
        self.current_checkpoint_path = str(loaded.path)
        self.status = f"Loaded checkpoint: {loaded.path}"
        self.terminated = False
        self.last_hint = ""
        self._auto_play_if_needed()

    def load_best_checkpoint(self) -> dict:
        payload = self.dashboard()
        runtime = payload.get("runtime", {})
        best_path = runtime.get("best_checkpoint") or runtime.get("latest_checkpoint")
        if not best_path:
            return {"ok": False, "error": "no_checkpoint_available"}
        self.play_checkpoint(best_path, opponent=self.opponent, human_side="black" if self.human_side == Board.BLACK else "white")
        return {"ok": True, "path": best_path}

    def reset(self, board_size: int, forbidden_moves: bool, opponent: str, human_side: str) -> None:
        self._ensure_network_board_size(board_size)
        self.rule_config = RuleConfig(board_size=board_size, win_length=5, enable_forbidden_moves=forbidden_moves)
        self.board = Board(self.rule_config)
        self.opponent = opponent
        self.human_side = Board.BLACK if human_side == "black" else Board.WHITE
        self.status = "Black to move"
        self.terminated = False
        self.last_hint = ""
        self._auto_play_if_needed()

    def play_checkpoint(self, checkpoint_path: str, *, opponent: str, human_side: str) -> dict:
        loaded = load_model_from_checkpoint(checkpoint_path, device=self.device, use_best=True)
        self.network = loaded.model
        self.rule_config = loaded.rule_config
        self.board = Board(self.rule_config)
        self.opponent = opponent
        self.human_side = Board.BLACK if human_side == "black" else Board.WHITE
        self.current_checkpoint_path = str(loaded.path)
        self.status = f"Playing checkpoint: {loaded.path.name}"
        self.terminated = False
        self.last_hint = ""
        self._auto_play_if_needed()
        return {"ok": True, "path": str(loaded.path)}

    def state(self) -> dict:
        board_state = self.board.to_dict()
        board_state["illegal_reasons"] = self._illegal_reason_map() if self.board.current_player == self.human_side and not self.terminated else {}
        heatmap_payload = self._heatmap_payload() if not self.terminated else {}
        return {
            "board": board_state,
            "status": self.status,
            "terminated": self.terminated,
            "current_player": int(self.board.current_player),
            "forbidden_enabled": self.rule_config.enable_forbidden_moves,
            "human_side": "black" if self.human_side == Board.BLACK else "white",
            "last_hint": self.last_hint,
            "current_checkpoint_path": self.current_checkpoint_path,
            "current_checkpoint_label": Path(self.current_checkpoint_path).name if self.current_checkpoint_path else "scratch",
            **heatmap_payload,
        }

    def dashboard(self) -> dict:
        if not self.dashboard_dir:
            return {"history": [], "latest": None, "runtime": {}}
        summary_path = self.dashboard_dir / "summary.json"
        if not summary_path.exists():
            return {"history": [], "latest": None, "runtime": {}}
        return json.loads(summary_path.read_text(encoding="utf-8"))

    def human_move(self, action: int) -> dict:
        if self.terminated:
            return {"ok": False, "error": "game_finished"}
        if self.board.current_player != self.human_side:
            return {"ok": False, "error": "not_human_turn"}
        try:
            result = self.board.apply_action(action)
        except ValueError as exc:
            self.status = str(exc)
            self.last_hint = self.board.illegal_action_reason(action) or str(exc)
            return {"ok": False, "error": str(exc)}
        self._update_status(result)
        if not result.terminated:
            self._play_ai_turn()
        return {"ok": True}

    def _play_ai_turn(self) -> None:
        if self.opponent == "random":
            action = RandomPlayer().select_action(self.board)
        else:
            runner = MCTSRunner(self.network, self.mcts_config, device=self.device)
            visit_probs = runner.search(self.board, add_noise=False)
            action = runner.select_action(visit_probs, move_count=999)
        result = self.board.apply_action(action)
        self._update_status(result)

    def _update_status(self, result) -> None:
        self.last_hint = ""
        if result.terminated:
            self.terminated = True
            if result.is_draw:
                self.status = "Draw"
            else:
                side = "Black" if result.winner == Board.BLACK else "White"
                self.status = f"{side} wins"
        else:
            side = "Black" if self.board.current_player == Board.BLACK else "White"
            actor = "human" if self.board.current_player == self.human_side else "AI"
            self.status = f"{side} to move ({actor})"

    def _auto_play_if_needed(self) -> None:
        if not self.terminated and self.board.current_player != self.human_side:
            self._play_ai_turn()

    def _illegal_reason_map(self) -> dict[str, str]:
        reasons: dict[str, str] = {}
        for action in self.board._all_empty_actions():
            reason = self.board.illegal_action_reason(action)
            if reason:
                reasons[str(action)] = reason
        return reasons

    def _heatmap_payload(self) -> dict:
        runner = MCTSRunner(self.network, self.mcts_config, device=self.device)
        analysis = runner.analyze(self.board, add_noise=False)
        visit_probs = analysis["visit_probs"]
        policy_probs = analysis["policy_probs"]
        legal_actions = self.board.legal_actions()
        visit_heatmap = {str(action): float(visit_probs[action]) for action in legal_actions}
        policy_heatmap = {str(action): float(policy_probs[action]) for action in legal_actions}
        visit_recommendation = self._recommendation_from_probs(visit_probs, legal_actions)
        policy_recommendation = self._recommendation_from_probs(policy_probs, legal_actions)
        return {
            "heatmaps": {"visit": visit_heatmap, "policy": policy_heatmap},
            "recommendations": {"visit": visit_recommendation, "policy": policy_recommendation},
            "root_value": float(analysis["root_value"]),
            "prior_value": float(analysis["policy_value"]),
        }

    def _recommendation_from_probs(self, probs, legal_actions: list[int]) -> dict:
        if not legal_actions:
            return {"action": None, "coord": None, "prob": 0.0}
        action = int(max(legal_actions, key=lambda candidate: float(probs[candidate])))
        return {
            "action": action,
            "coord": list(self.board.action_to_coord(action)),
            "prob": float(probs[action]),
        }


class Handler(BaseHTTPRequestHandler):
    controller: WebGameController

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send_html(HTML)
            return
        if path == "/api/state":
            self._send_json(self.controller.state())
            return
        if path == "/api/dashboard":
            self._send_json(self.controller.dashboard())
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        data = self._read_json()
        if path == "/api/new-game":
            self.controller.reset(
                board_size=int(data.get("size", 9)),
                forbidden_moves=bool(data.get("forbidden_moves", False)),
                opponent=str(data.get("opponent", "mcts")),
                human_side=str(data.get("human_side", "black")),
            )
            self._send_json({"ok": True})
            return
        if path == "/api/move":
            response = self.controller.human_move(int(data["action"]))
            self._send_json(response)
            return
        if path == "/api/load-checkpoint":
            path_value = str(data.get("path", "")).strip()
            if not path_value:
                self._send_json({"ok": False, "error": "missing_path"})
                return
            self.controller.load_checkpoint(path_value)
            self._send_json({"ok": True, "path": path_value})
            return
        if path == "/api/play-checkpoint":
            path_value = str(data.get("path", "")).strip()
            if not path_value:
                self._send_json({"ok": False, "error": "missing_path"})
                return
            payload = self.controller.play_checkpoint(
                path_value,
                opponent=str(data.get("opponent", "mcts")),
                human_side=str(data.get("human_side", "black")),
            )
            self._send_json(payload)
            return
        if path == "/api/load-best":
            self._send_json(self.controller.load_best_checkpoint())
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args) -> None:
        return

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length).decode("utf-8") if length else "{}"
        return json.loads(payload or "{}")

    def _send_html(self, html: str) -> None:
        encoded = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(self, payload: dict) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local web UI for AiGobang.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--forbidden-moves", action="store_true")
    parser.add_argument("--opponent", choices=["mcts", "random"], default="mcts")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--dashboard-dir", type=str, default="outputs/default_run")
    args = parser.parse_args()

    controller = WebGameController(
        board_size=args.size,
        forbidden_moves=args.forbidden_moves,
        opponent=args.opponent,
        dashboard_dir=args.dashboard_dir,
    )
    if args.checkpoint:
        controller.load_checkpoint(args.checkpoint)
    Handler.controller = controller
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Web UI running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
