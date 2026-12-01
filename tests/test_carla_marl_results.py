from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.carla_marl_results import generate_comparison, generate_experiment_report


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _experiment(root: Path, algorithm: str, offset: float = 0.0):
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({
        "algorithm": algorithm.lower(), "training_seeds": [1, 2],
        "validation_seeds": [3, 4], "scenario": "test", "town": "Town03",
    }), encoding="utf-8")
    (root / "provenance.json").write_text(json.dumps({
        "experiment_id": root.name, "selected_checkpoint": f"selected_{algorithm.lower()}.pt",
    }), encoding="utf-8")
    _write_csv(root / "training_metrics.csv", [
        {"training_seed": 1, "total_steps": 10, "team_reward_total": 2 + offset, "status": "complete"},
        {"training_seed": 2, "total_steps": 10, "team_reward_total": 3 + offset, "status": "complete"},
    ])
    _write_csv(root / "validation_metrics.csv", [
        {"selected_checkpoint": True, "status": "complete", "team_success": True,
         "route_completion_fraction": 1.0, "team_reward_total": 8 + offset},
        {"selected_checkpoint": True, "status": "complete", "team_success": False,
         "route_completion_fraction": 0.5, "team_reward_total": 4 + offset},
    ])
    _write_csv(root / "town03_evaluation.csv", [
        {"status": "complete", "team_success": True, "route_completion_fraction": 1.0,
         "team_reward_total": 10 + offset, "collision": False, "timeout": False,
         "outcome": "success", "candidate_decisions": 8,
         "candidate_pool_available_steps": 6, "group_size_0": 1, "group_size_1": 2,
         "group_size_2": 5},
        {"status": "complete", "team_success": False, "route_completion_fraction": 0.5,
         "team_reward_total": 2 + offset, "collision": True, "timeout": False,
         "outcome": "collision", "candidate_decisions": 8,
         "candidate_pool_available_steps": 4, "group_size_0": 2, "group_size_1": 4,
         "group_size_2": 2},
        {"status": "excluded", "reason": "reset failed", "team_success": "",
         "route_completion_fraction": "", "team_reward_total": "", "collision": "",
         "timeout": "", "outcome": "excluded", "candidate_decisions": 0,
         "candidate_pool_available_steps": 0, "group_size_0": 0, "group_size_1": 0,
         "group_size_2": 0},
    ])
    return root


def test_experiment_report_uses_saved_csv_and_emits_figures_and_index(tmp_path):
    root = _experiment(tmp_path / "vdn_run", "VDN")
    summary = generate_experiment_report(root)
    assert summary["evaluation_metrics"]["valid_episodes"] == 2
    assert summary["evaluation_metrics"]["failed_or_incomplete_episodes"] == 1
    assert summary["evaluation_metrics"]["collision_rate_among_valid_episodes"] == 0.5
    assert summary["evaluation_metrics"]["timeout_rate_denominator"] == 2
    assert summary["evaluation_metrics"]["candidate_decisions"] == 16
    assert summary["evaluation_metrics"]["group_size_agent_decisions"] == {"0": 3, "1": 6, "2": 7}
    assert len(summary["generated_figures"]) == 5
    assert all(Path(file).is_file() for figure in summary["generated_figures"] for file in figure["files"])
    assert (root / "results_summary.json").is_file()


def test_comparison_report_indexes_multiple_algorithms(tmp_path):
    vdn = _experiment(tmp_path / "vdn", "vdn")
    qmix = _experiment(tmp_path / "qmix", "qmix", offset=1.0)
    mappo = _experiment(tmp_path / "mappo", "mappo", offset=2.0)
    output = tmp_path / "comparison"
    summary = generate_comparison([mappo, qmix, vdn], output)
    assert [row["algorithm"] for row in summary["experiments"]] == ["VDN", "QMIX", "MAPPO"]
    assert len(summary["generated_figures"]) == 5
    assert (output / "results_summary.json").is_file()
    assert all(Path(file).is_file() for figure in summary["generated_figures"] for file in figure["files"])
