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
    :root {
      color-scheme: dark;
      --bg: #070b14;
      --bg-soft: #0d1324;
      --panel: rgba(15, 23, 42, 0.86);
      --panel-strong: rgba(17, 24, 39, 0.96);
      --line: rgba(148, 163, 184, 0.22);
      --line-strong: rgba(125, 211, 252, 0.38);
      --text: #e5edf7;
      --muted: #94a3b8;
      --brand: #38bdf8;
      --brand-2: #a78bfa;
      --ok: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
      --wood: #d9a85f;
      --wood-dark: #925f2c;
      --shadow: 0 24px 80px rgba(0, 0, 0, 0.42);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background:
        radial-gradient(circle at 18% 8%, rgba(56, 189, 248, 0.2), transparent 28%),
        radial-gradient(circle at 78% 0%, rgba(167, 139, 250, 0.2), transparent 30%),
        radial-gradient(circle at 50% 100%, rgba(34, 197, 94, 0.08), transparent 36%),
        var(--bg);
      color: var(--text);
    }
    body::before {
      content: '';
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image: linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
      background-size: 42px 42px;
      mask-image: linear-gradient(to bottom, rgba(0,0,0,0.45), transparent 70%);
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(300px, 360px) minmax(520px, 1fr) minmax(360px, 470px);
      gap: 18px;
      padding: 18px;
      align-items: start;
    }
    .panel {
      position: relative;
      overflow: hidden;
      background: linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(15, 23, 42, 0.78));
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 18px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
    }
    .panel::before {
      content: '';
      position: absolute;
      inset: 0 0 auto 0;
      height: 1px;
      background: linear-gradient(90deg, transparent, rgba(125, 211, 252, 0.7), transparent);
      opacity: 0.75;
    }
    h1, h2, h3 { margin: 0 0 14px; letter-spacing: -0.02em; }
    h1 {
      font-size: 32px;
      line-height: 1;
      background: linear-gradient(135deg, #f8fafc, #7dd3fc 48%, #c4b5fd);
      -webkit-background-clip: text;
      color: transparent;
    }
    h2 { font-size: 20px; color: #f8fafc; }
    h3 { font-size: 14px; color: #cbd5e1; margin-top: 18px; text-transform: uppercase; letter-spacing: 0.08em; }
    .controls label, label {
      display: block;
      margin-bottom: 12px;
      color: #cbd5e1;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.03em;
      text-transform: uppercase;
    }
    .controls select, .controls input, .controls button, select, input, button {
      width: 100%;
      margin-top: 7px;
      padding: 10px 12px;
      border-radius: 14px;
      border: 1px solid rgba(148, 163, 184, 0.28);
      background: rgba(2, 6, 23, 0.72);
      color: var(--text);
      outline: none;
      transition: border-color 0.16s ease, box-shadow 0.16s ease, transform 0.16s ease, background 0.16s ease;
    }
    input:focus, select:focus { border-color: var(--brand); box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.12); }
    button {
      cursor: pointer;
      border-color: rgba(56, 189, 248, 0.35);
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(167, 139, 250, 0.16));
      font-weight: 800;
    }
    button:hover:not(:disabled) { transform: translateY(-1px); border-color: rgba(125, 211, 252, 0.75); box-shadow: 0 10px 26px rgba(56, 189, 248, 0.14); }
    button:disabled { cursor: not-allowed; opacity: 0.55; }
    .actions { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .inline-controls { display: grid; grid-template-columns: 1fr 96px; gap: 10px; align-items: end; }
    .status {
      margin: 14px 0;
      padding: 13px 14px;
      border-radius: 16px;
      border: 1px solid rgba(56, 189, 248, 0.28);
      background: linear-gradient(135deg, rgba(8, 47, 73, 0.6), rgba(30, 41, 59, 0.65));
      color: #e0f2fe;
      font-weight: 800;
    }
    .small { font-size: 12px; color: var(--muted); margin-top: 8px; line-height: 1.55; }
    .legend { display: flex; gap: 8px; margin-top: 12px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
    .legend::before { content: 'Legend'; color: #e2e8f0; font-weight: 800; }
    .board {
      display: grid;
      gap: 0;
      width: fit-content;
      max-width: 100%;
      margin: 0 auto;
      padding: 18px;
      border-radius: 22px;
      background:
        linear-gradient(90deg, rgba(120, 53, 15, 0.18) 1px, transparent 1px),
        linear-gradient(rgba(120, 53, 15, 0.18) 1px, transparent 1px),
        radial-gradient(circle at 30% 24%, rgba(255, 255, 255, 0.18), transparent 22%),
        linear-gradient(135deg, #e6b86e, #c98f45 52%, #9a642e);
      background-size: 42px 42px, 42px 42px, auto, auto;
      border: 1px solid rgba(255, 236, 179, 0.34);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.28), inset 0 -14px 30px rgba(87, 44, 12, 0.18), 0 28px 70px rgba(0,0,0,0.38);
    }
    .cell {
      position: relative;
      width: 42px;
      height: 42px;
      border: none;
      border-radius: 0;
      margin: 0;
      padding: 0;
      background: transparent;
      color: transparent;
      cursor: pointer;
      font-size: 0;
      box-shadow: inset 1px 0 rgba(89, 47, 16, 0.35), inset 0 1px rgba(89, 47, 16, 0.35);
      transition: transform 0.08s ease, background 0.12s ease, filter 0.12s ease;
    }
    .cell::before {
      content: '';
      position: absolute;
      left: 50%; top: 50%;
      width: 7px; height: 7px;
      transform: translate(-50%, -50%);
      border-radius: 50%;
      background: rgba(88, 48, 17, 0.45);
    }
    .cell::after {
      content: '';
      position: absolute;
      left: 50%; top: 50%;
      width: 30px; height: 30px;
      transform: translate(-50%, -50%) scale(0);
      border-radius: 999px;
      transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    .cell:hover:not(:disabled) { transform: scale(1.03); background: rgba(255, 255, 255, 0.16); }
    .cell.black::after {
      transform: translate(-50%, -50%) scale(1);
      background: radial-gradient(circle at 34% 28%, #64748b, #111827 34%, #020617 76%);
      box-shadow: 0 7px 16px rgba(0,0,0,0.48), inset -5px -5px 10px rgba(0,0,0,0.52), inset 4px 4px 8px rgba(255,255,255,0.16);
    }
    .cell.white::after {
      transform: translate(-50%, -50%) scale(1);
      background: radial-gradient(circle at 34% 28%, #ffffff, #e2e8f0 44%, #b6c2d2 82%);
      box-shadow: 0 7px 16px rgba(0,0,0,0.32), inset -5px -5px 10px rgba(100,116,139,0.22), inset 4px 4px 8px rgba(255,255,255,0.8);
    }
    .cell.legal:not(.black):not(.white) { outline: 1px solid rgba(14, 165, 233, 0.24); outline-offset: -7px; }
    .cell.illegal:not(.black):not(.white) { background: rgba(239, 68, 68, 0.2); }
    .cell.recommended:not(.black):not(.white) { box-shadow: inset 0 0 0 3px rgba(245, 158, 11, 0.95), 0 0 22px rgba(245, 158, 11, 0.42); border-radius: 10px; }
    .metric {
      padding: 11px 0;
      border-bottom: 1px solid rgba(148, 163, 184, 0.16);
      display: flex;
      justify-content: space-between;
      gap: 10px;
    }
    canvas { width: 100%; height: 220px; background: rgba(2, 6, 23, 0.72); border: 1px solid rgba(148, 163, 184, 0.16); border-radius: 16px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; overflow: hidden; border-radius: 14px; }
    th, td { border-bottom: 1px solid rgba(148, 163, 184, 0.14); padding: 9px 7px; text-align: left; }
    th { color: #bae6fd; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }
    tr:hover td { background: rgba(56, 189, 248, 0.08); }
    .selected-row { background: rgba(56, 189, 248, 0.16); }
    .badge-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
    .badge { display: inline-block; padding: 6px 10px; border-radius: 999px; background: rgba(30, 41, 59, 0.82); border: 1px solid rgba(148, 163, 184, 0.28); font-size: 12px; color: #cbd5e1; font-weight: 800; }
    .badge-accent { background: rgba(59, 130, 246, 0.18); border-color: #60a5fa; color: #bfdbfe; }
    .badge-ok { background: rgba(34, 197, 94, 0.16); border-color: #4ade80; color: #bbf7d0; }
    .badge-alert { background: rgba(239, 68, 68, 0.18); border-color: #f87171; color: #fecaca; }
    .text-button { width: auto; padding: 0; margin-top: 0; border: none; background: transparent; color: #7dd3fc; cursor: pointer; font-size: 12px; text-decoration: underline; box-shadow: none; }
    .text-button:hover { color: #bae6fd; transform: none; box-shadow: none; }
    .rule-examples { margin-top: 10px; padding: 12px; border-radius: 16px; border: 1px solid rgba(148, 163, 184, 0.18); background: rgba(2, 6, 23, 0.52); }
    .rule-examples.hidden, .is-hidden { display: none; }
    .rule-examples-title { font-size: 12px; font-weight: 800; color: #e2e8f0; margin-bottom: 6px; }
    .rule-example-grid { display: grid; gap: 10px; margin-top: 10px; }
    .rule-example-card { padding: 10px; border-radius: 14px; background: rgba(2, 6, 23, 0.58); border: 1px solid rgba(148, 163, 184, 0.16); }
    .rule-example-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .rule-example-name { font-size: 12px; font-weight: 800; color: #f8fafc; margin-bottom: 4px; }
    .rule-example-desc, .rule-example-state { font-size: 12px; color: var(--muted); }
    .rule-example-toggle { width: auto; padding: 5px 9px; border-radius: 999px; font-size: 11px; }
    .rule-example-hover { margin-top: 8px; padding: 8px 10px; border-radius: 10px; background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(148, 163, 184, 0.16); font-size: 12px; color: var(--muted); min-height: 18px; display: flex; align-items: center; gap: 8px; }
    .rule-example-hover.hover-horizontal { color: #fcd34d; border-color: rgba(245, 158, 11, 0.45); background: rgba(120, 53, 15, 0.22); }
    .rule-example-hover.hover-vertical { color: #7dd3fc; border-color: rgba(56, 189, 248, 0.45); background: rgba(8, 47, 73, 0.22); }
    .rule-example-hover.hover-center { color: #f9a8d4; border-color: rgba(244, 114, 182, 0.45); background: rgba(80, 7, 36, 0.22); }
    .rule-example-hover-badge { display: none; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 800; border: 1px solid currentColor; white-space: nowrap; }
    .rule-example-hover.has-badge .rule-example-hover-badge { display: inline-block; }
    .rule-example-hover-text { flex: 1; min-width: 0; }
    .mini-board { display: grid; gap: 3px; width: fit-content; margin-top: 8px; }
    .mini-cell { width: 18px; height: 18px; border-radius: 5px; border: 1px solid #334155; background: #e2e8f0; color: transparent; }
    .mini-cell.black { background: #0f172a; }
    .mini-cell.target { background: #7f1d1d; border-color: #f87171; }
    .mini-cell.target.black { background: #991b1b; }
    .mini-cell.inspectable { cursor: pointer; }
    .mini-cell.highlighted-horizontal { border-color: #f59e0b; box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.9), 0 0 10px rgba(245, 158, 11, 0.26); }
    .mini-cell.highlighted-vertical { border-color: #38bdf8; box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.9), 0 0 10px rgba(56, 189, 248, 0.26); }
    .mini-cell.highlighted-center { border-color: #f472b6; box-shadow: 0 0 0 1px rgba(244, 114, 182, 0.9), 0 0 10px rgba(244, 114, 182, 0.26); }
    .mini-legend { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 8px; font-size: 11px; color: var(--muted); }
    .mini-legend span::before { content: ''; display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; border: 1px solid #475569; background: #e2e8f0; }
    .mini-legend .legend-black::before { background: #0f172a; }
    .mini-legend .legend-target::before { background: #991b1b; border-color: #f87171; }
    .mini-legend .legend-hover-horizontal::before { background: rgba(245, 158, 11, 0.2); border-color: #f59e0b; }
    .mini-legend .legend-hover-vertical::before { background: rgba(56, 189, 248, 0.2); border-color: #38bdf8; }
    .mini-legend .legend-hover-center::before { background: rgba(244, 114, 182, 0.2); border-color: #f472b6; }
    .progress-container { position: relative; margin-top: 10px; }
    .progress-track { width: 100%; height: 12px; border-radius: 999px; background: rgba(2, 6, 23, 0.72); border: 1px solid rgba(148, 163, 184, 0.2); overflow: hidden; cursor: pointer; }
    .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #38bdf8, #a78bfa, #22c55e); transition: width 0.12s ease; }
    .progress-tooltip { position: absolute; top: -34px; left: 0; transform: translateX(-50%); padding: 4px 8px; border-radius: 8px; background: rgba(2, 6, 23, 0.96); border: 1px solid #475569; color: #e2e8f0; font-size: 12px; white-space: nowrap; pointer-events: none; opacity: 0; transition: opacity 0.08s ease; }
    .progress-tooltip.visible { opacity: 1; }
    @media (max-width: 1280px) { .layout { grid-template-columns: 340px 1fr; } .layout > .panel:nth-child(3) { grid-column: 1 / -1; } }
    @media (max-width: 860px) { .layout { grid-template-columns: 1fr; padding: 10px; } .cell { width: 34px; height: 34px; } .board { padding: 12px; background-size: 34px 34px, 34px 34px, auto, auto; } }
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
      <div class=\"badge-row\">
        <span id=\"ruleSizeBadge\" class=\"badge\">size=9</span>
        <span id=\"ruleForbiddenBadge\" class=\"badge\">forbidden=off</span>
      </div>
      <div class=\"small\"><button id=\"ruleForbiddenExamplesToggle\" class=\"text-button\" type=\"button\">查看示例</button></div>
      <div id=\"ruleForbiddenExamples\" class=\"rule-examples hidden\"></div>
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
      <label>Battle Search
        <input id=\"battleSearch\" type=\"text\" placeholder=\"Search checkpoint name\">
      </label>
      <label>Battle Filter
        <select id=\"battleFilterCheckpoint\">
          <option value=\"\">All Checkpoints</option>
        </select>
      </label>
      <label>Quick Filter
        <select id=\"battleHighlightedOnly\">
          <option value=\"false\">Show All</option>
          <option value=\"true\">Only Highlighted</option>
        </select>
      </label>
      <label>Auto Scroll
        <select id=\"autoScrollToggle\">
          <option value=\"true\">Enabled</option>
          <option value=\"false\">Disabled</option>
        </select>
      </label>
      <label>Battle Sort
        <select id=\"battleSort\">
          <option value=\"elo_delta_desc\">Elo Delta</option>
          <option value=\"win_rate_desc\">Win Rate</option>
        </select>
      </label>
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
      <label>Replay Speed
        <select id=\"replaySpeed\">
          <option value=\"800\">0.5x</option>
          <option value=\"500\" selected>1x</option>
          <option value=\"250\">2x</option>
          <option value=\"120\">4x</option>
        </select>
      </label>
      <div class=\"inline-controls\">
        <label>Replay Move
          <input id=\"replayMoveSlider\" type=\"range\" min=\"0\" max=\"0\" value=\"0\">
        </label>
        <label>Move No.
          <input id=\"replayMoveNumber\" type=\"number\" min=\"0\" value=\"0\">
        </label>
      </div>
      <div id=\"replayMoveMeta\" class=\"small\">move 0 / 0 (0.0%)</div>
      <div id=\"replayMoveHoverMeta\" class=\"small\">hover preview will appear here.</div>
      <div class=\"progress-container\">
        <div id=\"replayMoveTooltip\" class=\"progress-tooltip\"></div>
        <div class=\"progress-track\"><div id=\"replayMoveProgress\" class=\"progress-fill\"></div></div>
      </div>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"replayPrev\">Prev Move</button>
        <button id=\"replayNext\">Next Move</button>
      </div>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"replayStart\">To Start</button>
        <button id=\"replayEnd\">To End</button>
      </div>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"replayAutoPlay\">Auto Play</button>
        <button id=\"replayPause\">Pause</button>
      </div>
      <label>Highlighted Side
        <select id=\"highlightedSide\">
          <option value=\"black\">Checkpoint As Black</option>
          <option value=\"white\">Checkpoint As White</option>
        </select>
      </label>
      <div class=\"actions\" style=\"margin-top: 8px;\">
        <button id=\"playHighlighted\">Play Highlighted</button>
        <button id=\"clearHighlight\">Clear Highlight</button>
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
    let replayTimer = null;
    let selectedCheckpointLabel = null;
    let lastAutoScrolledLabel = null;
    let eloLineGeometries = [];
    let currentBattleMatches = [];
    const AUTO_SCROLL_STORAGE_KEY = 'aigobang.autoScrollEnabled';
    const HEATMAP_VIEW_STORAGE_KEY = 'aigobang.heatmapView';
    const REPLAY_SPEED_STORAGE_KEY = 'aigobang.replaySpeed';
    const BATTLE_SORT_STORAGE_KEY = 'aigobang.battleSort';
    const BATTLE_SEARCH_STORAGE_KEY = 'aigobang.battleSearch';
    const BATTLE_HIGHLIGHTED_ONLY_STORAGE_KEY = 'aigobang.battleHighlightedOnly';
    const FORBIDDEN_EXAMPLES_HTML = `
      <div class="rule-examples-title">Renju forbidden examples for black</div>
      <div class="small">Each card starts from the position before black moves. Click the toggle to compare the board before and after the target move is played.</div>
      <div class="mini-legend">
        <span class="legend-black">existing black stone</span>
        <span class="legend-target">target move</span>
        <span>empty point</span>
        <span class="legend-hover-horizontal">hover: horizontal source</span>
        <span class="legend-hover-vertical">hover: vertical source</span>
        <span class="legend-hover-center">hover: trigger point</span>
      </div>
      <div class="rule-example-grid">
        <div class="rule-example-card">
          <div class="rule-example-header">
            <div>
              <div class="rule-example-name">Overline</div>
              <div class="rule-example-state">落子前</div>
            </div>
            <button class="rule-example-toggle" type="button">查看落子后</button>
          </div>
          <div class="rule-example-desc">The target extends an existing line to six or more in a row.</div>
          <div class="rule-example-board before mini-board" style="grid-template-columns: repeat(7, 18px);">
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="这颗黑子属于将被连成六子的主线。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="这颗黑子继续延长同一条横向连线。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="这颗黑子与目标点相邻，会参与形成长连。"></span>
            <span class="mini-cell target inspectable" data-focus="overline-line" data-explain="目标点一旦落下，就会把左右两边黑子接成六连，构成 overline。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="目标点右侧这颗黑子会被并入同一条六连。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="最右侧这颗黑子让这条线达到六子以上，因此判为禁手。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
          </div>
          <div class="rule-example-board after mini-board is-hidden" style="grid-template-columns: repeat(7, 18px);">
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="这里已经成为长连的一部分。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="这颗黑子和相邻棋子连续相接。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="它与目标点共同撑起六连。"></span>
            <span class="mini-cell target black inspectable" data-focus="overline-line" data-explain="目标点落下后把整条横线连成六子，这就是 overline 的来源。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="目标点右侧依旧处在同一条长连上。"></span>
            <span class="mini-cell black inspectable" data-focus="overline-line" data-explain="这一端使连续黑子数超过五，黑方因此禁手。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
          </div>
          <div class="rule-example-hover"><span class="rule-example-hover-badge"></span><span class="rule-example-hover-text">悬浮到相关格，查看哪一条线最终变成了六连。</span></div>
        </div>
        <div class="rule-example-card">
          <div class="rule-example-header">
            <div>
              <div class="rule-example-name">Double-three</div>
              <div class="rule-example-state">落子前</div>
            </div>
            <button class="rule-example-toggle" type="button">查看落子后</button>
          </div>
          <div class="rule-example-desc">The target simultaneously creates two open-threes, one horizontal and one vertical.</div>
          <div class="rule-example-board before mini-board" style="grid-template-columns: repeat(5, 18px);">
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-vertical" data-explain="这颗黑子是纵向活三的上半段来源。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-horizontal" data-explain="这颗黑子是横向活三的左半段来源。"></span>
            <span class="mini-cell target inspectable" data-focus="double-three-center" data-explain="目标点会同时补全横向和纵向两个活三，这是 double-three 的关键。"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-horizontal" data-explain="这颗黑子是横向活三的右半段来源。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-vertical" data-explain="这颗黑子是纵向活三的下半段来源。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
          </div>
          <div class="rule-example-board after mini-board is-hidden" style="grid-template-columns: repeat(5, 18px);">
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-vertical" data-explain="落子后，这颗子与中心点构成纵向活三的一端。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-horizontal" data-explain="落子后，这颗子与中心点构成横向活三的左侧。"></span>
            <span class="mini-cell target black inspectable" data-focus="double-three-center" data-explain="中心点一落下，横纵两个方向都变成活三，因此被判 double-three。"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-horizontal" data-explain="落子后，这颗子与中心点构成横向活三的右侧。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-three-vertical" data-explain="这颗子和上方黑子一起，让纵向也成为活三。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
          </div>
          <div class="rule-example-hover"><span class="rule-example-hover-badge"></span><span class="rule-example-hover-text">悬浮横向或纵向来源格，分别查看两条活三是如何同时出现的。</span></div>
        </div>
        <div class="rule-example-card">
          <div class="rule-example-header">
            <div>
              <div class="rule-example-name">Double-four</div>
              <div class="rule-example-state">落子前</div>
            </div>
            <button class="rule-example-toggle" type="button">查看落子后</button>
          </div>
          <div class="rule-example-desc">The target creates two different fours at once, so black threatens two immediate wins.</div>
          <div class="rule-example-board before mini-board" style="grid-template-columns: repeat(5, 18px);">
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="这颗黑子是纵向冲四来源的上端。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="这颗黑子和中心点相连，会参与形成纵向冲四。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="这颗黑子是横向冲四来源的左翼。"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="这颗黑子紧邻中心点，会参与形成横向冲四。"></span>
            <span class="mini-cell target inspectable" data-focus="double-four-center" data-explain="目标点同时补强横向和纵向两个四，这就是 double-four 的核心。"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="这颗黑子是横向冲四来源的右翼。"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="最右这颗黑子让横向威胁达到四连。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="这颗黑子是纵向冲四来源的下端。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="更远的一颗黑子让纵向威胁也能在落子后成四。"></span>
            <span class="mini-cell empty"></span>
          </div>
          <div class="rule-example-board after mini-board is-hidden" style="grid-template-columns: repeat(5, 18px);">
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="纵向这一端已经被纳入成形的冲四线路。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="中心点上方这颗子与其连成纵向冲四。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="这颗子处在横向冲四的左侧延展上。"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="它和中心点相邻，横向四连由此成形。"></span>
            <span class="mini-cell target black inspectable" data-focus="double-four-center" data-explain="目标点落下后，同时制造横向和纵向两个四，黑方拥有双重立即胜威胁。"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="这颗子是横向冲四的右半段。"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-horizontal" data-explain="右端这颗子使横向威胁完整闭合。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="纵向下半段也已连上中心点。"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell empty"></span>
            <span class="mini-cell black inspectable" data-focus="double-four-vertical" data-explain="最下端这颗子让纵向也形成另一条四连威胁。"></span>
            <span class="mini-cell empty"></span>
          </div>
          <div class="rule-example-hover"><span class="rule-example-hover-badge"></span><span class="rule-example-hover-text">悬浮横向或纵向来源格，查看两条冲四为什么会同时成立。</span></div>
        </div>
      </div>
      <div class="small">Exact five is still legal: if the target move makes exactly five in a row, black wins instead of triggering a forbidden move.</div>
    `;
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
      const boardSize = current && current.board ? current.board.size : 9;
      const forbidden = current && current.forbidden_enabled ? 'on' : 'off';
      const sizeBadge = document.getElementById('ruleSizeBadge');
      const forbiddenBadge = document.getElementById('ruleForbiddenBadge');
      const examplesToggle = document.getElementById('ruleForbiddenExamplesToggle');
      const examplesPanel = document.getElementById('ruleForbiddenExamples');
      sizeBadge.textContent = `▣ size=${boardSize}`;
      forbiddenBadge.textContent = `${forbidden === 'on' ? '⚠' : '✓'} forbidden=${forbidden}`;
      sizeBadge.title = `Board size is locked to ${boardSize}x${boardSize} for the current game or checkpoint.`;
      forbiddenBadge.title = forbidden === 'on'
        ? 'Renju-style black forbidden moves are enabled. Black may not play overline, double-three, or double-four patterns; exact five remains legal.'
        : 'Forbidden move rules are disabled. Both sides may play any legal empty point, including shapes that Renju would forbid for black.';
      sizeBadge.className = 'badge badge-accent';
      forbiddenBadge.className = forbidden === 'on' ? 'badge badge-alert' : 'badge badge-ok';
      examplesToggle.textContent = forbidden === 'on' ? '查看示例' : '查看禁手示例';
      examplesToggle.title = forbidden === 'on'
        ? 'Show typical overline, double-three, and double-four patterns that would be forbidden for black.'
        : 'Show the Renju forbidden patterns that would apply if forbidden moves were enabled.';
      examplesPanel.innerHTML = FORBIDDEN_EXAMPLES_HTML;
      initializeForbiddenExampleCards();
    }
    function selectedReplaySpeedMs() {
      return Number(document.getElementById('replaySpeed').value || 500);
    }
    function selectedHighlightedHumanSide() {
      return document.getElementById('highlightedSide').value === 'black' ? 'white' : 'black';
    }
    function highlightedOnlyEnabled() {
      return document.getElementById('battleHighlightedOnly').value === 'true';
    }
    function autoScrollEnabled() {
      return document.getElementById('autoScrollToggle').value === 'true';
    }
    function loadAutoScrollPreference() {
      const stored = window.localStorage.getItem(AUTO_SCROLL_STORAGE_KEY);
      if (stored === 'true' || stored === 'false') {
        document.getElementById('autoScrollToggle').value = stored;
      }
    }
    function saveAutoScrollPreference() {
      window.localStorage.setItem(AUTO_SCROLL_STORAGE_KEY, document.getElementById('autoScrollToggle').value);
    }
    function loadHeatmapPreference() {
      const stored = window.localStorage.getItem(HEATMAP_VIEW_STORAGE_KEY);
      if (stored === 'visit' || stored === 'policy') {
        document.getElementById('heatmapView').value = stored;
      }
    }
    function saveHeatmapPreference() {
      window.localStorage.setItem(HEATMAP_VIEW_STORAGE_KEY, document.getElementById('heatmapView').value);
    }
    function loadReplaySpeedPreference() {
      const stored = window.localStorage.getItem(REPLAY_SPEED_STORAGE_KEY);
      if (stored && Array.from(document.getElementById('replaySpeed').options).some((option) => option.value === stored)) {
        document.getElementById('replaySpeed').value = stored;
      }
    }
    function saveReplaySpeedPreference() {
      window.localStorage.setItem(REPLAY_SPEED_STORAGE_KEY, document.getElementById('replaySpeed').value);
    }
    function loadBattleSortPreference() {
      const stored = window.localStorage.getItem(BATTLE_SORT_STORAGE_KEY);
      if (stored && Array.from(document.getElementById('battleSort').options).some((option) => option.value === stored)) {
        document.getElementById('battleSort').value = stored;
      }
    }
    function saveBattleSortPreference() {
      window.localStorage.setItem(BATTLE_SORT_STORAGE_KEY, document.getElementById('battleSort').value);
    }
    function loadBattleSearchPreference() {
      const stored = window.localStorage.getItem(BATTLE_SEARCH_STORAGE_KEY);
      if (stored !== null) {
        document.getElementById('battleSearch').value = stored;
      }
    }
    function saveBattleSearchPreference() {
      window.localStorage.setItem(BATTLE_SEARCH_STORAGE_KEY, document.getElementById('battleSearch').value);
    }
    function loadBattleHighlightedOnlyPreference() {
      const stored = window.localStorage.getItem(BATTLE_HIGHLIGHTED_ONLY_STORAGE_KEY);
      if (stored && Array.from(document.getElementById('battleHighlightedOnly').options).some((option) => option.value === stored)) {
        document.getElementById('battleHighlightedOnly').value = stored;
      }
    }
    function saveBattleHighlightedOnlyPreference() {
      window.localStorage.setItem(BATTLE_HIGHLIGHTED_ONLY_STORAGE_KEY, document.getElementById('battleHighlightedOnly').value);
    }
    function hideReplayTooltip() {
      const tooltip = document.getElementById('replayMoveTooltip');
      tooltip.classList.remove('visible');
      tooltip.textContent = '';
    }
    function updateReplayTooltip(event, previewMove) {
      const track = event.currentTarget;
      const tooltip = document.getElementById('replayMoveTooltip');
      const rect = track.getBoundingClientRect();
      const ratio = rect.width > 0 ? Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) : 0;
      tooltip.textContent = `move ${previewMove}`;
      tooltip.style.left = `${ratio * rect.width}px`;
      tooltip.classList.add('visible');
    }
    function exampleHighlightClass(focus) {
      if (!focus) return 'highlighted-center';
      if (focus.includes('vertical')) return 'highlighted-vertical';
      if (focus.includes('center')) return 'highlighted-center';
      return 'highlighted-horizontal';
    }
    function exampleHoverMetaClass(highlightClass) {
      if (highlightClass === 'highlighted-vertical') return 'hover-vertical';
      if (highlightClass === 'highlighted-center') return 'hover-center';
      return 'hover-horizontal';
    }
    function exampleHoverMetaLabel(highlightClass) {
      if (highlightClass === 'highlighted-vertical') return '↓ 纵向来源';
      if (highlightClass === 'highlighted-center') return '◎ 中心触发';
      return '→ 横向来源';
    }
    function clearExampleHighlights(scope) {
      scope.querySelectorAll('.mini-cell.highlighted-horizontal, .mini-cell.highlighted-vertical, .mini-cell.highlighted-center').forEach((node) => {
        node.classList.remove('highlighted-horizontal', 'highlighted-vertical', 'highlighted-center');
      });
    }
    function initializeForbiddenExampleCards() {
      document.querySelectorAll('.rule-example-card').forEach((card) => {
        const button = card.querySelector('.rule-example-toggle');
        const state = card.querySelector('.rule-example-state');
        const beforeBoard = card.querySelector('.rule-example-board.before');
        const afterBoard = card.querySelector('.rule-example-board.after');
        const hoverMeta = card.querySelector('.rule-example-hover');
        const hoverMetaBadge = card.querySelector('.rule-example-hover-badge');
        const hoverMetaText = card.querySelector('.rule-example-hover-text');
        const defaultHoverText = hoverMetaText ? hoverMetaText.textContent : (hoverMeta ? hoverMeta.textContent : '');
        const hoverMetaClasses = ['hover-horizontal', 'hover-vertical', 'hover-center'];
        if (!button || !state || !beforeBoard || !afterBoard) return;
        button.onclick = () => {
          const showingBefore = !beforeBoard.classList.contains('is-hidden');
          beforeBoard.classList.toggle('is-hidden', showingBefore);
          afterBoard.classList.toggle('is-hidden', !showingBefore);
          state.textContent = showingBefore ? '落子后' : '落子前';
          button.textContent = showingBefore ? '切回落子前' : '查看落子后';
          if (hoverMeta) {
            hoverMeta.classList.remove(...hoverMetaClasses);
            hoverMeta.classList.remove('has-badge');
          }
          if (hoverMetaText) {
            hoverMetaText.textContent = defaultHoverText;
          }
          if (hoverMetaBadge) {
            hoverMetaBadge.textContent = '';
          }
          clearExampleHighlights(card);
        };
        const inspectableCells = card.querySelectorAll('.mini-cell.inspectable[data-focus]');
        inspectableCells.forEach((cell) => {
          cell.onmouseenter = () => {
            const visibleBoard = beforeBoard.classList.contains('is-hidden') ? afterBoard : beforeBoard;
            if (!visibleBoard.contains(cell)) return;
            const focus = cell.dataset.focus || '';
            const explain = cell.dataset.explain || defaultHoverText;
            const highlightClass = exampleHighlightClass(focus);
            clearExampleHighlights(visibleBoard);
            if (focus) {
              visibleBoard.querySelectorAll(`.mini-cell[data-focus="${focus}"]`).forEach((node) => node.classList.add(highlightClass));
            } else {
              cell.classList.add(highlightClass);
            }
            if (hoverMeta) {
              hoverMeta.classList.remove(...hoverMetaClasses);
              hoverMeta.classList.add(exampleHoverMetaClass(highlightClass));
              hoverMeta.classList.add('has-badge');
            }
            if (hoverMetaText) {
              hoverMetaText.textContent = explain;
            }
            if (hoverMetaBadge) {
              hoverMetaBadge.textContent = exampleHoverMetaLabel(highlightClass);
            }
          };
          cell.onmouseleave = () => {
            const visibleBoard = beforeBoard.classList.contains('is-hidden') ? afterBoard : beforeBoard;
            clearExampleHighlights(visibleBoard);
            if (hoverMeta) {
              hoverMeta.classList.remove(...hoverMetaClasses);
              hoverMeta.classList.remove('has-badge');
            }
            if (hoverMetaText) {
              hoverMetaText.textContent = defaultHoverText;
            }
            if (hoverMetaBadge) {
              hoverMetaBadge.textContent = '';
            }
          };
        });
      });
    }
    function stopReplayAutoPlay() {
      if (replayTimer !== null) {
        clearInterval(replayTimer);
        replayTimer = null;
      }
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
      populateBattleFilterOptions(battles.standings || []);
      currentBattleMatches = sortBattleMatches(filterBattleMatches(battles.matches || []));
      document.getElementById('checkpointSelect').innerHTML = checkpoints.length
        ? checkpoints.map(item => `<option value=\"${item.path}\">${item.label} (iter ${item.iteration})</option>`).join('')
        : '<option value="">No checkpoints</option>';
      document.getElementById('standings').innerHTML = (battles.standings || []).map(item => `<tr data-checkpoint-label=\"${item.label}\" class=\"standing-row ${selectedCheckpointLabel === item.label ? 'selected-row' : ''}\"><td>${item.label}</td><td>${Number(item.elo || 0).toFixed(1)}</td><td>${Number(item.score || 0).toFixed(1)}</td><td>${item.wins}-${item.losses}-${item.draws}</td></tr>`).join('');
      document.getElementById('battleMatches').innerHTML = currentBattleMatches.map(item => `<tr data-match-id=\"${item.match_id}\" class=\"battle-row ${selectedCheckpointLabel !== null && (item.challenger === selectedCheckpointLabel || item.incumbent === selectedCheckpointLabel) ? 'selected-row' : ''}\"><td>${item.challenger} vs ${item.incumbent}</td><td>${Number(item.summary.win_rate || 0).toFixed(3)}</td><td>${Number(item.challenger_elo_delta || 0).toFixed(1)}</td></tr>`).join('');
      drawEloChart(battles.standings || []);
      bindBattleRows(currentBattleMatches);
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
    function populateBattleFilterOptions(standings) {
      const select = document.getElementById('battleFilterCheckpoint');
      const previous = select.value;
      const labels = standings.map((item) => item.label);
      select.innerHTML = '<option value=\"\">All Checkpoints</option>' + labels.map((label) => `<option value=\"${label}\">${label}</option>`).join('');
      if (labels.includes(previous) || previous === '') {
        select.value = previous;
      }
    }
    function filterBattleMatches(matches) {
      const keyword = (document.getElementById('battleSearch').value || '').trim().toLowerCase();
      const checkpoint = document.getElementById('battleFilterCheckpoint').value || '';
      return matches.filter((match) => {
        const text = `${match.challenger} ${match.incumbent}`.toLowerCase();
        const matchesKeyword = keyword === '' || text.includes(keyword);
        const matchesCheckpoint = checkpoint === '' || match.challenger === checkpoint || match.incumbent === checkpoint;
        const matchesHighlighted = !highlightedOnlyEnabled() || (selectedCheckpointLabel !== null && (match.challenger === selectedCheckpointLabel || match.incumbent === selectedCheckpointLabel));
        return matchesKeyword && matchesCheckpoint && matchesHighlighted;
      });
    }
    function sortBattleMatches(matches) {
      const mode = document.getElementById('battleSort').value;
      const sorted = [...matches];
      if (mode === 'win_rate_desc') {
        sorted.sort((a, b) => Number(b.summary.win_rate || 0) - Number(a.summary.win_rate || 0));
      } else {
        sorted.sort((a, b) => Math.abs(Number(b.challenger_elo_delta || 0)) - Math.abs(Number(a.challenger_elo_delta || 0)));
      }
      return sorted;
    }
    function bindBattleRows(matches) {
      document.querySelectorAll('.battle-row').forEach((row) => {
        row.onclick = () => {
          const match = matches.find((candidate) => candidate.match_id === row.dataset.matchId);
          if (!match || !match.summary || !match.summary.game_records || !match.summary.game_records.length) return;
          stopReplayAutoPlay();
          populateReplayGameSelect(match);
          replayState = {match, game: match.summary.game_records[0], moveIndex: 0};
          selectedCheckpointLabel = match.challenger;
          refreshCheckpointHighlights();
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
      eloLineGeometries = [];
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
        const highlighted = selectedCheckpointLabel === null || selectedCheckpointLabel === item.label;
        const points = [];
        ctx.strokeStyle = colors[index % colors.length];
        ctx.globalAlpha = highlighted ? 1.0 : 0.25;
        ctx.lineWidth = highlighted ? 3 : 1.5;
        ctx.beginPath();
        history.forEach((point, pointIndex) => {
          const x = 20 + (canvas.width - 40) * (Number(point.step || pointIndex) / Math.max(maxStep - 1, 1));
          const y = canvas.height - 20 - (canvas.height - 40) * ((Number(point.elo || 0) - minValue) / Math.max(maxValue - minValue, 1));
          points.push({x, y});
          if (pointIndex === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = colors[index % colors.length];
        ctx.globalAlpha = 1.0;
        ctx.fillText(item.label, 20, 15 + index * 14);
        eloLineGeometries.push({label: item.label, points});
      });
      canvas.onclick = (event) => {
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        const x = (event.clientX - rect.left) * scaleX;
        const y = (event.clientY - rect.top) * scaleY;
        let best = null;
        let bestDistance = Infinity;
        eloLineGeometries.forEach((line) => {
          line.points.forEach((point) => {
            const distance = Math.hypot(point.x - x, point.y - y);
            if (distance < bestDistance) {
              bestDistance = distance;
              best = line.label;
            }
          });
        });
        if (best && bestDistance <= 18) {
          selectedCheckpointLabel = selectedCheckpointLabel === best ? null : best;
          refreshCheckpointHighlights();
          drawEloChart(standings);
        }
      };
    }
    function refreshCheckpointHighlights() {
      const shouldAutoScroll = autoScrollEnabled() && selectedCheckpointLabel !== null && selectedCheckpointLabel !== lastAutoScrolledLabel;
      document.querySelectorAll('.standing-row').forEach((row) => {
        row.classList.toggle('selected-row', selectedCheckpointLabel !== null && row.dataset.checkpointLabel === selectedCheckpointLabel);
      });
      document.querySelectorAll('.battle-row').forEach((row) => {
        const match = currentBattleMatches.find((candidate) => candidate.match_id === row.dataset.matchId);
        const highlighted = !!match && selectedCheckpointLabel !== null && (match.challenger === selectedCheckpointLabel || match.incumbent === selectedCheckpointLabel);
        row.classList.toggle('selected-row', highlighted);
      });
      if (shouldAutoScroll) {
        const standingRow = document.querySelector(`.standing-row[data-checkpoint-label="${selectedCheckpointLabel}"]`);
        if (standingRow) {
          standingRow.scrollIntoView({block: 'nearest', behavior: 'smooth'});
        }
        const battleRow = Array.from(document.querySelectorAll('.battle-row')).find((row) => row.classList.contains('selected-row'));
        if (battleRow) {
          battleRow.scrollIntoView({block: 'nearest', behavior: 'smooth'});
        }
        lastAutoScrolledLabel = selectedCheckpointLabel;
      }
      if (selectedCheckpointLabel === null) {
        lastAutoScrolledLabel = null;
      }
      if (!autoScrollEnabled()) {
        lastAutoScrolledLabel = selectedCheckpointLabel;
      }
    }
    function populateReplayGameSelect(match) {
      const select = document.getElementById('replayGameSelect');
      const games = (match.summary && match.summary.game_records) || [];
      select.innerHTML = games.length
        ? games.map((game, index) => `<option value=\"${index}\">Game ${game.game_index} - winner ${game.winner_label}</option>`).join('')
        : '<option value=\"\">No games</option>';
      select.value = '0';
    }
    function renderReplay() {
      const root = document.getElementById('replayBoard');
      const meta = document.getElementById('replayMeta');
      const slider = document.getElementById('replayMoveSlider');
      if (!replayState.game) {
        meta.textContent = 'Click a battle row to load replay.';
        root.innerHTML = '';
        document.getElementById('replayGameSelect').innerHTML = '<option value=\"\">No game selected</option>';
        slider.min = '0';
        slider.max = '0';
        slider.value = '0';
        document.getElementById('replayMoveNumber').value = '0';
        document.getElementById('replayMoveMeta').textContent = 'move 0 / 0 (0.0%)';
        document.getElementById('replayMoveHoverMeta').textContent = 'hover preview will appear here.';
        document.getElementById('replayMoveProgress').style.width = '0%';
        hideReplayTooltip();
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
      slider.min = '0';
      slider.max = String(replayState.game.moves.length);
      slider.value = String(replayState.moveIndex);
      document.getElementById('replayMoveNumber').min = '0';
      document.getElementById('replayMoveNumber').max = String(replayState.game.moves.length);
      document.getElementById('replayMoveNumber').value = String(replayState.moveIndex);
      const totalMoves = replayState.game.moves.length;
      const progress = totalMoves > 0 ? (replayState.moveIndex / totalMoves) * 100.0 : 0.0;
      document.getElementById('replayMoveMeta').textContent = `move ${replayState.moveIndex} / ${totalMoves} (${progress.toFixed(1)}%)`;
      document.getElementById('replayMoveProgress').style.width = `${progress}%`;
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
      saveHeatmapPreference();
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
    document.querySelector('.progress-track').onmousemove = (event) => {
      if (!replayState.game) {
        document.getElementById('replayMoveHoverMeta').textContent = 'hover preview will appear here.';
        hideReplayTooltip();
        return;
      }
      const rect = event.currentTarget.getBoundingClientRect();
      const ratio = rect.width > 0 ? Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) : 0;
      const previewMove = Math.round(ratio * replayState.game.moves.length);
      document.getElementById('replayMoveHoverMeta').textContent = `click to jump to move ${previewMove}`;
      updateReplayTooltip(event, previewMove);
    };
    document.querySelector('.progress-track').onmouseleave = () => {
      document.getElementById('replayMoveHoverMeta').textContent = 'hover preview will appear here.';
      hideReplayTooltip();
    };
    document.querySelector('.progress-track').onclick = (event) => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      const rect = event.currentTarget.getBoundingClientRect();
      const ratio = rect.width > 0 ? Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) : 0;
      replayState.moveIndex = Math.round(ratio * replayState.game.moves.length);
      renderReplay();
    };
    document.getElementById('replayPrev').onclick = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      replayState.moveIndex = Math.max(0, replayState.moveIndex - 1);
      renderReplay();
    };
    document.getElementById('replayNext').onclick = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      replayState.moveIndex = Math.min(replayState.game.moves.length, replayState.moveIndex + 1);
      renderReplay();
    };
    document.getElementById('replayGameSelect').onchange = () => {
      if (!replayState.match) return;
      stopReplayAutoPlay();
      const index = Number(document.getElementById('replayGameSelect').value || 0);
      const games = replayState.match.summary.game_records || [];
      replayState.game = games[index] || null;
      replayState.moveIndex = 0;
      renderReplay();
    };
    document.getElementById('replayStart').onclick = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      replayState.moveIndex = 0;
      renderReplay();
    };
    document.getElementById('replayEnd').onclick = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      replayState.moveIndex = replayState.game.moves.length;
      renderReplay();
    };
    document.getElementById('replayAutoPlay').onclick = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      replayTimer = setInterval(() => {
        if (!replayState.game || replayState.moveIndex >= replayState.game.moves.length) {
          stopReplayAutoPlay();
          return;
        }
        replayState.moveIndex += 1;
        renderReplay();
      }, selectedReplaySpeedMs());
    };
    document.getElementById('replayPause').onclick = () => {
      stopReplayAutoPlay();
    };
    document.getElementById('replaySpeed').onchange = () => {
      saveReplaySpeedPreference();
      if (replayTimer !== null) {
        document.getElementById('replayAutoPlay').onclick();
      }
    };
    document.getElementById('replayMoveSlider').oninput = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      replayState.moveIndex = Number(document.getElementById('replayMoveSlider').value || 0);
      renderReplay();
    };
    document.getElementById('replayMoveNumber').oninput = () => {
      if (!replayState.game) return;
      stopReplayAutoPlay();
      const maxMove = replayState.game.moves.length;
      const value = Math.max(0, Math.min(maxMove, Number(document.getElementById('replayMoveNumber').value || 0)));
      replayState.moveIndex = value;
      renderReplay();
    };
    document.getElementById('battleSort').onchange = () => {
      saveBattleSortPreference();
      if (dashboardPayload) refreshDashboard();
    };
    document.getElementById('battleSearch').oninput = () => {
      saveBattleSearchPreference();
      if (dashboardPayload) refreshDashboard();
    };
    document.getElementById('battleFilterCheckpoint').onchange = () => {
      if (dashboardPayload) refreshDashboard();
    };
    document.getElementById('battleHighlightedOnly').onchange = () => {
      saveBattleHighlightedOnlyPreference();
      if (dashboardPayload) refreshDashboard();
    };
    document.getElementById('ruleForbiddenExamplesToggle').onclick = () => {
      const panel = document.getElementById('ruleForbiddenExamples');
      panel.classList.toggle('hidden');
      document.getElementById('ruleForbiddenExamplesToggle').textContent = panel.classList.contains('hidden') ? '查看示例' : '收起示例';
    };
    document.getElementById('autoScrollToggle').onchange = () => {
      saveAutoScrollPreference();
      if (selectedCheckpointLabel === null) {
        lastAutoScrolledLabel = null;
      } else if (!autoScrollEnabled()) {
        lastAutoScrolledLabel = selectedCheckpointLabel;
      } else {
        lastAutoScrolledLabel = null;
      }
      refreshCheckpointHighlights();
    };
    document.getElementById('playHighlighted').onclick = async () => {
      if (!selectedCheckpointLabel || !dashboardPayload) return;
      const checkpoints = (dashboardPayload.runtime && dashboardPayload.runtime.checkpoints) || [];
      const selected = checkpoints.find((item) => item.label === selectedCheckpointLabel);
      if (!selected) return;
      const currentBoardSize = Number(document.getElementById('size').value || 9);
      const currentForbidden = document.getElementById('forbidden').value === 'true';
      const selectedIteration = selected.iteration;
      const currentRulesChanged = current && ((current.board && current.board.size !== currentBoardSize) || current.forbidden_enabled !== currentForbidden);
      await request('/api/play-checkpoint', {
        method: 'POST',
        body: JSON.stringify({
          path: selected.path,
          opponent: document.getElementById('opponent').value,
          human_side: selectedHighlightedHumanSide(),
        }),
      });
      document.getElementById('humanSide').value = selectedHighlightedHumanSide();
      document.getElementById('checkpointSelect').value = selected.path;
      await refreshState();
      document.getElementById('size').value = String(current.board.size);
      document.getElementById('forbidden').value = current.forbidden_enabled ? 'true' : 'false';
      if (currentRulesChanged) {
        setStatus(`Playing ${selectedCheckpointLabel} (iter ${selectedIteration}) with locked rules: size=${current.board.size}, forbidden=${current.forbidden_enabled ? 'on' : 'off'}`);
      }
    };
    document.getElementById('clearHighlight').onclick = () => {
      selectedCheckpointLabel = null;
      refreshCheckpointHighlights();
      if (dashboardPayload) {
        const battles = (dashboardPayload.runtime && dashboardPayload.runtime.checkpoint_battles) || {standings: []};
        drawEloChart(battles.standings || []);
      }
    };
    document.getElementById('refreshDashboard').onclick = refreshDashboard;
    loadAutoScrollPreference();
    loadHeatmapPreference();
    loadReplaySpeedPreference();
    loadBattleSortPreference();
    loadBattleSearchPreference();
    loadBattleHighlightedOnlyPreference();
    refreshState();
  </script>
</body>
</html>
"""


class WebGameController:
    def __init__(self, board_size: int, forbidden_moves: bool, opponent: str, dashboard_dir: str | None = None) -> None:
        self.dashboard_dir = Path(dashboard_dir) if dashboard_dir else None
        self._summary_path = self.dashboard_dir / "summary.json" if self.dashboard_dir else None
        self._metrics_path = self.dashboard_dir / "metrics.jsonl" if self.dashboard_dir else None
        self._dashboard_cache: dict | None = None
        self._dashboard_cache_mtime_ns: int | None = None
        self._dashboard_cache_size: int | None = None
        self._metrics_cache: list[dict] = []
        self._metrics_cache_size = 0
        self._metrics_cache_mtime_ns: int | None = None
        self._metrics_cache_offset = 0
        self._summary_snapshot_cache: list[dict] = []
        self._summary_snapshot_cache_mtime_ns: int | None = None
        self.device = "cpu"
        self.mcts_config = MCTSConfig(num_simulations=96, c_puct=1.5, dirichlet_alpha=0.3, dirichlet_epsilon=0.0, temperature_moves=0)
        self._mcts_runner: MCTSRunner | None = None
        self.network = PolicyValueNet(board_size=board_size)
        self.opponent = opponent
        self.human_side = Board.BLACK
        self.rule_config = RuleConfig(board_size=board_size, win_length=5, enable_forbidden_moves=forbidden_moves)
        self.board = Board(self.rule_config)
        self.status = "Black to move"
        self.terminated = False
        self.last_hint = ""
        self.current_checkpoint_path: str | None = None

    def _set_network(self, network: PolicyValueNet) -> None:
        self.network = network
        self._mcts_runner = None

    def _runner(self) -> MCTSRunner:
        if self._mcts_runner is None:
            self._mcts_runner = MCTSRunner(self.network, self.mcts_config, device=self.device)
        return self._mcts_runner

    def _ensure_network_board_size(self, board_size: int) -> None:
        head = getattr(self.network, "policy_head", None)
        linear = head[-1] if head is not None else None
        output_size = getattr(linear, "out_features", None)
        if output_size == board_size * board_size:
            return
        self._set_network(PolicyValueNet(board_size=board_size))

    def load_checkpoint(self, checkpoint_path: str) -> None:
        loaded = load_model_from_checkpoint(checkpoint_path, device=self.device, use_best=True)
        self._set_network(loaded.model)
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
        self._set_network(loaded.model)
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
        if self._summary_path is None:
            return {"history": [], "latest": None, "runtime": {}}
        if not self._summary_path.exists():
            self._dashboard_cache = None
            self._dashboard_cache_mtime_ns = None
            self._dashboard_cache_size = None
            return {"history": [], "latest": None, "runtime": {}}
        stat = self._summary_path.stat()
        mtime_ns = stat.st_mtime_ns
        size = stat.st_size
        if self._dashboard_cache is not None and self._dashboard_cache_mtime_ns == mtime_ns and self._dashboard_cache_size == size:
            return self._dashboard_cache
        payload = json.loads(self._summary_path.read_text(encoding="utf-8"))
        self._dashboard_cache = self._hydrate_dashboard_payload(payload)
        self._dashboard_cache_mtime_ns = mtime_ns
        self._dashboard_cache_size = size
        return self._dashboard_cache

    def _hydrate_dashboard_payload(self, payload: dict) -> dict:
        history = payload.get("history", [])
        history_count = int(payload.get("history_count", len(history)))
        if len(history) >= history_count:
            payload["latest"] = payload.get("latest") or (history[-1] if history else None)
            return payload

        history_start_index = int(payload.get("history_start_index", max(0, history_count - len(history))))
        snapshot_count = int(payload.get("snapshot_count", 0))
        snapshot_name = str(payload.get("snapshot_path", "summary.snapshot.json"))
        snapshot_path = self.dashboard_dir / snapshot_name if self.dashboard_dir else None
        snapshot_history = self._load_summary_snapshot(snapshot_path, snapshot_count) if snapshot_count > 0 and snapshot_path else []

        if history_start_index == len(snapshot_history):
            full_history = snapshot_history + history
        else:
            full_history = self._load_metrics_history(history_count)
            if history and len(full_history) >= history_start_index:
                full_history = full_history[:history_start_index] + history

        payload["history"] = full_history
        payload["latest"] = payload.get("latest") or (full_history[-1] if full_history else None)
        return payload

    def _load_summary_snapshot(self, snapshot_path: Path, snapshot_count: int) -> list[dict]:
        if not snapshot_path.exists():
            self._summary_snapshot_cache = []
            self._summary_snapshot_cache_mtime_ns = None
            return []
        mtime_ns = snapshot_path.stat().st_mtime_ns
        if self._summary_snapshot_cache_mtime_ns != mtime_ns:
            payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
            self._summary_snapshot_cache = list(payload.get("history", []))
            self._summary_snapshot_cache_mtime_ns = mtime_ns
        return self._summary_snapshot_cache[:snapshot_count]

    def _load_metrics_history(self, expected_count: int) -> list[dict]:
        if self._metrics_path is None or not self._metrics_path.exists():
            self._metrics_cache = []
            self._metrics_cache_size = 0
            self._metrics_cache_offset = 0
            self._metrics_cache_mtime_ns = None
            return []
        stat = self._metrics_path.stat()
        size = stat.st_size
        mtime_ns = stat.st_mtime_ns
        if self._metrics_cache_mtime_ns == mtime_ns and self._metrics_cache_size == size:
            return self._metrics_cache[:expected_count]
        if self._metrics_cache_mtime_ns is not None and size >= self._metrics_cache_offset and size >= self._metrics_cache_size:
            with self._metrics_path.open("r", encoding="utf-8") as handle:
                handle.seek(self._metrics_cache_offset)
                for line in handle:
                    line = line.strip()
                    if line:
                        self._metrics_cache.append(json.loads(line))
                self._metrics_cache_offset = handle.tell()
        else:
            self._metrics_cache = []
            with self._metrics_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        self._metrics_cache.append(json.loads(line))
                self._metrics_cache_offset = handle.tell()
        self._metrics_cache_size = size
        self._metrics_cache_mtime_ns = mtime_ns
        return self._metrics_cache[:expected_count]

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
            runner = self._runner()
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
        runner = self._runner()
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
