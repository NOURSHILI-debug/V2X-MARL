"""CARLA-free tests for project readiness validation."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.milestone9.project_readiness import check_readiness


def _protocol():
    return {
        "variants": ["fixed_radius_k", "random_k", "learned_k"],
        "same_training_scenarios_for_all_variants": True,
        "training": {"towns": ["Town03"], "scenarios": ["s1"], "seeds": [1, 2], "seeds_per_variant": 2},
        "validation": {"towns": ["Town03"], "seeds": [3, 4]},
        "evaluation": {"unseen_towns": ["Town04"], "seeds": [5, 6]},
        "group_size": {"k": 2, "policy": "fixed_max_slots_with_padding_when_short",
                       "fixed_radius_m": 25, "effective_size_analysis": "primary_comparison_stratified_by_matched_selected_count"},
        "checkpoint_selection_rule": "highest_mean_complete_episode_team_reward_total_among_generation_centers",
        "failure_policy": {"max_retries": 1, "exclude_after_retries": True},
        "algorithm_reproductions": {
            name: {"implementation": "carla_adapter_added", "carla_reproduced": False, "required_for_project": True}
            for name in ("vdn", "qmix", "mappo")
        },
        "runner_supported_towns": ["Town03", "Town04", "Town05"],
        "outputs": {"root": "results/new", "checkpoint": "results/new/model.npz",
                    "provenance": "results/new/provenance.json", "trace": "results/new/trace.jsonl"},
    }


def test_readiness_reports_incomplete_carla_reproduction_but_supported_town_configuration():
    result = check_readiness(_protocol(), repo_root=Path.cwd())
    assert result["status"] == "NO_GO"
    assert any("VDN" in issue or "vdn" in issue for issue in result["issues"])
    assert result["requirements"]["runner_supported_towns"] == ["Town03", "Town04", "Town05"]
    assert result["carla_launched"] is False


def test_readiness_fails_missing_variants_seed_leakage_and_output_collision(tmp_path):
    protocol = _protocol()
    protocol["variants"] = ["random_k"]
    protocol["evaluation"]["seeds"] = [2]
    (tmp_path / "results/new").mkdir(parents=True)
    result = check_readiness(protocol, repo_root=tmp_path)
    assert result["status"] == "NO_GO"
    joined = "\n".join(result["issues"])
    assert "fixed_radius_k" in joined
    assert "disjoint" in joined
    assert "already exist" in joined


def test_checked_in_protocol_is_structurally_valid_but_readiness_no_go():
    config_path = Path("configs/milestone9_grouping_pretraining_protocol.json")
    result = check_readiness(json.loads(config_path.read_text(encoding="utf-8")))
    assert result["status"] == "NO_GO"
    assert result["requirements"]["training_seed_count"] == 2
    assert result["requirements"]["evaluation_towns"] == ["Town04", "Town05"]
