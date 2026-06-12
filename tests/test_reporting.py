import json
from pathlib import Path

from aigobang.train.reporting import TrainingReporter


def test_reporting_writes_summary_and_dashboard(tmp_path: Path) -> None:
    reporter = TrainingReporter(tmp_path)
    history = [{'iteration': 1, 'total_loss': 2.5, 'eval_win_rate': 0.75, 'buffer_size': 128, 'promoted': 1, 'eval_average_moves': 22.0}]
    reporter.write(history, {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})

    summary = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))
    dashboard = (tmp_path / 'dashboard.html').read_text(encoding='utf-8')
    metrics = (tmp_path / 'metrics.jsonl').read_text(encoding='utf-8')

    assert summary['latest']['iteration'] == 1
    assert 'AiGobang Training Dashboard' in dashboard
    assert 'eval_win_rate' in metrics
