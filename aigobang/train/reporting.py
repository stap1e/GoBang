from __future__ import annotations

import json
from pathlib import Path


DASHBOARD_TEMPLATE = """<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <title>AiGobang Training Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }
    .card { background: #111827; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    .label { font-size: 12px; color: #94a3b8; text-transform: uppercase; }
    .value { font-size: 24px; margin-top: 8px; word-break: break-word; }
    .panel { background: #111827; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
    canvas { width: 100%; height: 260px; background: #020617; border-radius: 8px; }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 10px 8px; border-bottom: 1px solid #1e293b; text-align: left; font-size: 14px; }
    .muted { color: #94a3b8; }
    select { width: 100%; padding: 10px; border-radius: 8px; background: #020617; color: #e2e8f0; border: 1px solid #334155; }
  </style>
</head>
<body>
  <h1>AiGobang Training Dashboard</h1>
  <div class=\"muted\">Open this file directly in your browser after each training run.</div>
  <div id=\"cards\" class=\"cards\"></div>
  <div class=\"grid\">
    <div class=\"panel\">
      <h2>Loss And Win Rate</h2>
      <canvas id=\"main-chart\" width=\"1200\" height=\"320\"></canvas>
    </div>
    <div class=\"panel\">
      <h2>Self-Play Samples</h2>
      <canvas id=\"sample-chart\" width=\"1200\" height=\"320\"></canvas>
    </div>
  </div>
  <div class=\"grid\">
    <div class=\"panel\">
      <h2>Checkpoint Selector</h2>
      <select id=\"checkpoint-select\"></select>
      <div id=\"checkpoint-meta\" class=\"muted\" style=\"margin-top: 12px;\"></div>
    </div>
    <div class=\"panel\">
      <h2>Checkpoint Battle Standings</h2>
      <table>
        <thead>
          <tr><th>Checkpoint</th><th>Elo</th><th>Score</th><th>W-L-D</th></tr>
        </thead>
        <tbody id=\"standings\"></tbody>
      </table>
    </div>
  </div>
  <div class=\"grid\">
    <div class=\"panel\">
      <h2>Elo History</h2>
      <canvas id=\"elo-chart\" width=\"1200\" height=\"320\"></canvas>
    </div>
  </div>
  <div class=\"grid\">
    <div class=\"panel\">
      <h2>Recent Metrics</h2>
      <table>
        <thead>
          <tr><th>Iter</th><th>Total Loss</th><th>Eval Win Rate</th><th>Samples</th><th>Promoted</th></tr>
        </thead>
        <tbody id=\"history\"></tbody>
      </table>
    </div>
    <div class=\"panel\">
      <h2>Checkpoint Battles</h2>
      <table>
        <thead>
          <tr><th>Challenger</th><th>Incumbent</th><th>Win Rate</th><th>Elo Delta</th><th>W-L-D</th></tr>
        </thead>
        <tbody id=\"matches\"></tbody>
      </table>
    </div>
  </div>
  <script>
    const payload = __PAYLOAD__;
    const history = payload.history || [];
    const runtime = payload.runtime || {};
    const battles = runtime.checkpoint_battles || {matches: [], standings: []};
    const latest = history.length ? history[history.length - 1] : null;
    const checkpoints = runtime.checkpoints || [];

    const cards = [
      ['Iterations', latest ? latest.iteration : 0],
      ['Eval Win Rate', latest ? Number(latest.eval_win_rate).toFixed(3) : '0.000'],
      ['Total Loss', latest ? Number(latest.total_loss).toFixed(4) : '0.0000'],
      ['Self-Play Samples', latest ? latest.self_play_examples : 0],
      ['Buffer Size', latest ? latest.buffer_size : 0],
      ['Battle Pairs', battles.matches ? battles.matches.length : 0],
      ['Top Elo', battles.standings && battles.standings.length ? Number(battles.standings[0].elo || 0).toFixed(1) : '1000.0'],
    ];
    document.getElementById('cards').innerHTML = cards.map(([label, value]) => `<div class=\"card\"><div class=\"label\">${label}</div><div class=\"value\">${value}</div></div>`).join('');

    document.getElementById('history').innerHTML = history.slice(-12).reverse().map(item => `
      <tr>
        <td>${item.iteration}</td>
        <td>${Number(item.total_loss || 0).toFixed(4)}</td>
        <td>${Number(item.eval_win_rate || 0).toFixed(3)}</td>
        <td>${item.self_play_examples || 0}</td>
        <td>${item.promoted ? 'yes' : 'no'}</td>
      </tr>
    `).join('');

    document.getElementById('standings').innerHTML = (battles.standings || []).map(item => `
      <tr>
        <td>${item.label}</td>
        <td>${Number(item.elo || 0).toFixed(1)}</td>
        <td>${Number(item.score || 0).toFixed(1)}</td>
        <td>${item.wins}-${item.losses}-${item.draws}</td>
      </tr>
    `).join('');

    document.getElementById('matches').innerHTML = (battles.matches || []).map(item => `
      <tr>
        <td>${item.challenger}</td>
        <td>${item.incumbent}</td>
        <td>${Number(item.summary.win_rate || 0).toFixed(3)}</td>
        <td>${Number(item.challenger_elo_delta || 0).toFixed(1)}</td>
        <td>${item.summary.challenger_wins}-${item.summary.incumbent_wins}-${item.summary.draws}</td>
      </tr>
    `).join('');

    const select = document.getElementById('checkpoint-select');
    select.innerHTML = checkpoints.length
      ? checkpoints.map(item => `<option value=\"${item.path}\">${item.label} (iter ${item.iteration})</option>`).join('')
      : '<option value="">No checkpoints found</option>';
    document.getElementById('checkpoint-meta').textContent = checkpoints.length
      ? `latest: ${runtime.latest_checkpoint || 'n/a'} | battle updated at iteration ${(battles.updated_iteration || 0)}`
      : 'No checkpoint metadata found.';

    function drawAxes(ctx, width, height) {
      ctx.fillStyle = '#020617';
      ctx.fillRect(0, 0, width, height);
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      for (let i = 0; i < 5; i += 1) {
        const y = 20 + (height - 40) * i / 4;
        ctx.beginPath();
        ctx.moveTo(40, y);
        ctx.lineTo(width - 20, y);
        ctx.stroke();
      }
    }

    function plotSeries(canvasId, series) {
      const canvas = document.getElementById(canvasId);
      const ctx = canvas.getContext('2d');
      const width = canvas.width;
      const height = canvas.height;
      drawAxes(ctx, width, height);
      if (history.length < 2) {
        ctx.fillStyle = '#94a3b8';
        ctx.fillText('Need at least two iterations to draw curves.', 50, 40);
        return;
      }
      series.forEach((entry, idx) => {
        const values = history.map(item => Number(item[entry.key] || 0));
        const maxValue = entry.max || Math.max(...values, 1e-6);
        ctx.strokeStyle = entry.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        values.forEach((value, index) => {
          const x = 40 + (width - 60) * index / (values.length - 1);
          const y = height - 20 - (height - 40) * value / maxValue;
          if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = entry.color;
        ctx.fillText(entry.label, 50 + idx * 140, 18);
      });
    }

    function plotEloHistory() {
      const canvas = document.getElementById('elo-chart');
      const ctx = canvas.getContext('2d');
      const width = canvas.width;
      const height = canvas.height;
      drawAxes(ctx, width, height);
      const standings = battles.standings || [];
      if (!standings.length) {
        ctx.fillStyle = '#94a3b8';
        ctx.fillText('No Elo history yet.', 50, 40);
        return;
      }
      const histories = standings.map(item => item.elo_history || []);
      const allValues = histories.flat().map(item => Number(item.elo || 0));
      const minValue = Math.min(...allValues, 1000);
      const maxValue = Math.max(...allValues, 1000);
      const maxStep = Math.max(...histories.map(history => Math.max(...history.map(point => Number(point.step || 0)), 0)), 1);
      const colors = ['#38bdf8', '#22c55e', '#f59e0b', '#e879f9', '#ef4444', '#14b8a6'];
      standings.forEach((item, idx) => {
        const line = item.elo_history || [];
        if (!line.length) return;
        ctx.strokeStyle = colors[idx % colors.length];
        ctx.lineWidth = 2;
        ctx.beginPath();
        line.forEach((point, index) => {
          const x = 40 + (width - 60) * Number(point.step || index) / Math.max(maxStep, 1);
          const y = height - 20 - (height - 40) * ((Number(point.elo || 0) - minValue) / Math.max(maxValue - minValue, 1));
          if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = colors[idx % colors.length];
        ctx.fillText(item.label, 50 + idx * 140, 18);
      });
    }

    plotSeries('main-chart', [
      {key: 'total_loss', color: '#38bdf8', label: 'total_loss'},
      {key: 'eval_win_rate', color: '#22c55e', label: 'eval_win_rate', max: 1},
      {key: 'self_play_black_wins', color: '#f59e0b', label: 'black_wins'},
      {key: 'self_play_white_wins', color: '#ef4444', label: 'white_wins'},
    ]);
    plotSeries('sample-chart', [
      {key: 'self_play_examples', color: '#a78bfa', label: 'self_play_examples'},
      {key: 'buffer_size', color: '#14b8a6', label: 'buffer_size'},
      {key: 'eval_average_moves', color: '#f97316', label: 'eval_average_moves'},
      {key: 'self_play_average_moves', color: '#e879f9', label: 'self_play_average_moves'},
    ]);
    plotEloHistory();
  </script>
</body>
</html>
"""


class TrainingReporter:
    def __init__(self, output_dir: str | Path, *, summary_snapshot_interval: int = 10) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.summary_path = self.output_dir / "summary.json"
        self.summary_snapshot_path = self.output_dir / "summary.snapshot.json"
        self.dashboard_path = self.output_dir / "dashboard.html"
        self.checkpoint_battles_path = self.output_dir / "checkpoint_battles.json"
        self.summary_snapshot_interval = max(1, int(summary_snapshot_interval))
        self._metrics_written_count = 0
        self._metrics_last_line: str | None = None
        self._summary_snapshot_count = 0
        self._bootstrap_metrics_state()
        self._bootstrap_summary_state()

    def write(self, history: list[dict], config: dict, runtime: dict | None = None) -> None:
        runtime = runtime or {}
        self._write_metrics_jsonl(history)
        self._write_summary(history, config, runtime)
        self._write_dashboard(history, config, runtime)
        self._write_checkpoint_battles(runtime)

    def _bootstrap_metrics_state(self) -> None:
        if not self.metrics_path.exists():
            return
        lines = self.metrics_path.read_text(encoding="utf-8").splitlines()
        self._metrics_written_count = len(lines)
        self._metrics_last_line = lines[-1] if lines else None

    def _bootstrap_summary_state(self) -> None:
        if self.summary_path.exists():
            payload = json.loads(self.summary_path.read_text(encoding="utf-8"))
            if "snapshot_count" in payload:
                self._summary_snapshot_count = int(payload.get("snapshot_count", 0))
                return
            self._summary_snapshot_count = len(payload.get("history", []))
            return
        if self.summary_snapshot_path.exists():
            payload = json.loads(self.summary_snapshot_path.read_text(encoding="utf-8"))
            self._summary_snapshot_count = int(payload.get("count", len(payload.get("history", []))))

    def _serialize_metrics_entry(self, entry: dict) -> str:
        return json.dumps(entry, ensure_ascii=True)

    def _write_metrics_jsonl(self, history: list[dict]) -> None:
        if not history:
            self.metrics_path.write_text("", encoding="utf-8")
            self._metrics_written_count = 0
            self._metrics_last_line = None
            return

        rewrite_full = False
        if self._metrics_written_count > len(history):
            rewrite_full = True
        elif self._metrics_written_count > 0:
            expected_last_line = self._serialize_metrics_entry(history[self._metrics_written_count - 1])
            if expected_last_line != self._metrics_last_line:
                rewrite_full = True

        if rewrite_full:
            with self.metrics_path.open("w", encoding="utf-8") as handle:
                for entry in history:
                    handle.write(self._serialize_metrics_entry(entry) + "\n")
            self._metrics_written_count = len(history)
            self._metrics_last_line = self._serialize_metrics_entry(history[-1])
            return

        if self._metrics_written_count == len(history):
            return

        with self.metrics_path.open("a", encoding="utf-8") as handle:
            for entry in history[self._metrics_written_count:]:
                serialized = self._serialize_metrics_entry(entry)
                handle.write(serialized + "\n")
                self._metrics_last_line = serialized
        self._metrics_written_count = len(history)

    def _write_summary_snapshot(self, history: list[dict]) -> None:
        payload = {"count": len(history), "history": history}
        self.summary_snapshot_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        self._summary_snapshot_count = len(history)

    def _write_summary(self, history: list[dict], config: dict, runtime: dict) -> None:
        if not history:
            self._write_summary_snapshot(history)
        elif self._summary_snapshot_count > len(history):
            self._write_summary_snapshot(history)
        elif len(history) - self._summary_snapshot_count >= self.summary_snapshot_interval:
            self._write_summary_snapshot(history)

        history_start_index = min(self._summary_snapshot_count, len(history))
        payload = {
            "config": config,
            "history": history[history_start_index:],
            "history_count": len(history),
            "history_start_index": history_start_index,
            "runtime": runtime,
            "latest": history[-1] if history else None,
            "metrics_path": self.metrics_path.name,
            "snapshot_path": self.summary_snapshot_path.name,
            "snapshot_count": self._summary_snapshot_count,
        }
        self.summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")

    def _write_dashboard(self, history: list[dict], config: dict, runtime: dict) -> None:
        payload = json.dumps({"history": history, "config": config, "runtime": runtime}, ensure_ascii=True)
        html = DASHBOARD_TEMPLATE.replace("__PAYLOAD__", payload)
        self.dashboard_path.write_text(html, encoding="utf-8")

    def _write_checkpoint_battles(self, runtime: dict) -> None:
        payload = runtime.get("checkpoint_battles", {})
        self.checkpoint_battles_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
