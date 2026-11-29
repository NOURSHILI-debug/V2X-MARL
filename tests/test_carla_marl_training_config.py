import json
from pathlib import Path

import pytest

from scripts.train_carla_marl import validate_training_config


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
