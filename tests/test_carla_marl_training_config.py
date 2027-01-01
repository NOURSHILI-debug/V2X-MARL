import json
from pathlib import Path

import pytest

from scripts.train_carla_marl import (
    ROUTE_PROGRESS_CHECKPOINT_RULE, _environment_kwargs, validate_training_config,
)


@pytest.mark.parametrize("algorithm", ["vdn", "qmix", "mappo"])
def test_checked_in_carla_marl_training_configs_validate_without_carla(algorithm):
    path = Path("configs") / f"carla_marl_{algorithm}.json"
    result = validate_training_config(json.loads(path.read_text(encoding="utf-8")))
    assert result["algorithm"] == algorithm
    assert result["training_seeds"] == [307, 317]
    assert result["evaluation_towns"] == ["Town04", "Town05"]
    assert result["carla_launched"] is False


def test_training_config_rejects_evaluation_town_and_seed_leakage(tmp_path):
    config = json.loads(Path("configs/carla_marl_vdn.json").read_text(encoding="utf-8"))
    config["town"] = "Town04"
    with pytest.raises(ValueError, match="Town03"):
        validate_training_config(config, repo_root=tmp_path)
    config["town"] = "Town03"
    config["validation_seeds"] = [307]
    with pytest.raises(ValueError, match="disjoint"):
        validate_training_config(config, repo_root=tmp_path)


@pytest.mark.parametrize("algorithm", ["vdn", "qmix", "mappo"])
def test_m224_bounded_configs_have_disjoint_town03_evaluation_and_update_budget(algorithm, tmp_path):
    path = Path("configs") / f"m224_carla_marl_{algorithm}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    # The real run output path now exists by design; validate the config's
    # safety rules against an isolated root instead of treating its own
    # preserved artifacts as an overwrite attempt.
    result = validate_training_config(config, repo_root=tmp_path)
    assert result["town03_evaluation_seeds"] == [377, 387]
    assert result["total_steps_per_training_seed"] == 1200
    assert config["selection_mode"] == "nearest_k" and config["selection_k"] == 2


def test_town03_evaluation_seed_must_be_disjoint(tmp_path):
    config = json.loads(Path("configs/m224_carla_marl_vdn.json").read_text(encoding="utf-8"))
    config["town03_evaluation_seeds"] = [357]
    with pytest.raises(ValueError, match="Town03 evaluation seeds must be disjoint"):
        validate_training_config(config, repo_root=tmp_path)


def test_marl_environment_receives_the_declared_cluster_spawn_and_v2x_contract():
    config = json.loads(Path("configs/m224_carla_marl_vdn.json").read_text(encoding="utf-8"))
    config.update({"spawn_mode": "cluster", "spawn_cluster_max_distance_m": 45.0,
                   "v2x_broadcasters": "cavs_and_background", "selection_radius_m": 25.0})
    fake_v2x_config = object()
    kwargs = _environment_kwargs(config, fake_v2x_config)
    assert kwargs["spawn_mode"] == "cluster"
    assert kwargs["spawn_cluster_max_distance"] == 45.0
    assert kwargs["v2x_broadcasters"] == "cavs_and_background"
    assert kwargs["selection_radius_m"] == 25.0
    assert kwargs["v2x_config"] is fake_v2x_config


def test_marl_training_rejects_a_declared_non_cluster_scenario(tmp_path):
    config = json.loads(Path("configs/carla_marl_vdn.json").read_text(encoding="utf-8"))
    config["spawn_mode"] = "default"
    with pytest.raises(ValueError, match="spawn_mode must be cluster"):
        validate_training_config(config, repo_root=tmp_path)


@pytest.mark.parametrize("algorithm", ["vdn", "qmix", "mappo"])
def test_m224b_pilot_configs_are_disjoint_clustered_and_non_overwriting(algorithm, tmp_path):
    path = Path("configs") / f"m224b_pilot_{algorithm}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    result = validate_training_config(config, repo_root=tmp_path)
    assert result["training_seeds"] == [2301]
    assert result["evaluation_scenarios_per_town"] == 2
    assert config["spawn_mode"] == "cluster"
    assert config["spawn_cluster_max_distance_m"] == 45.0
    assert config["output_dir"].startswith("results/carla_marl/m224b/")


@pytest.mark.parametrize("algorithm", ["vdn", "qmix", "mappo"])
def test_m224b_main_configs_use_five_seeds_and_the_d2_checkpoint_rule(algorithm, tmp_path):
    path = Path("configs") / f"m224b_main_{algorithm}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    result = validate_training_config(config, repo_root=tmp_path)
    assert result["training_seeds"] == [2311, 2321, 2331, 2341, 2351]
    expected_steps = 60000 if algorithm == "mappo" else int(config["total_steps"])
    assert result["total_steps_per_training_seed"] == expected_steps
    assert result["checkpoint_selection_rule"] == ROUTE_PROGRESS_CHECKPOINT_RULE
