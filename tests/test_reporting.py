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
    assert summary['history_count'] == 1
    assert summary['history_start_index'] == 0
    assert summary['snapshot_count'] == 0
    assert 'AiGobang Training Dashboard' in dashboard
    assert 'eval_win_rate' in metrics


def test_reporting_appends_new_metrics_entries_incrementally(tmp_path: Path) -> None:
    reporter = TrainingReporter(tmp_path)
    history = [{'iteration': 1, 'total_loss': 2.5}, {'iteration': 2, 'total_loss': 2.0}]

    reporter.write(history[:1], {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})
    first_metrics = (tmp_path / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(first_metrics) == 1

    reporter.write(history, {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})
    second_metrics = (tmp_path / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(second_metrics) == 2
    assert json.loads(second_metrics[0])['iteration'] == 1
    assert json.loads(second_metrics[1])['iteration'] == 2


def test_reporting_resume_does_not_duplicate_existing_metrics(tmp_path: Path) -> None:
    history = [{'iteration': 1, 'total_loss': 2.5}, {'iteration': 2, 'total_loss': 2.0}]
    reporter = TrainingReporter(tmp_path)
    reporter.write(history, {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})

    resumed_reporter = TrainingReporter(tmp_path)
    resumed_reporter.write(history, {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})
    resumed_reporter.write(history + [{'iteration': 3, 'total_loss': 1.8}], {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})

    metrics = (tmp_path / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(metrics) == 3
    assert [json.loads(line)['iteration'] for line in metrics] == [1, 2, 3]


def test_reporting_writes_periodic_summary_snapshot(tmp_path: Path) -> None:
    reporter = TrainingReporter(tmp_path, summary_snapshot_interval=2)
    history = [
        {'iteration': 1, 'total_loss': 2.5},
        {'iteration': 2, 'total_loss': 2.0},
        {'iteration': 3, 'total_loss': 1.8},
    ]

    reporter.write(history[:2], {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})
    reporter.write(history, {'board_size': 9}, {'latest_checkpoint': 'latest.pt'})

    summary = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))
    snapshot = json.loads((tmp_path / 'summary.snapshot.json').read_text(encoding='utf-8'))

    assert summary['history_count'] == 3
    assert summary['history_start_index'] == 2
    assert summary['snapshot_count'] == 2
    assert [item['iteration'] for item in summary['history']] == [3]
    assert snapshot['count'] == 2
    assert [item['iteration'] for item in snapshot['history']] == [1, 2]
