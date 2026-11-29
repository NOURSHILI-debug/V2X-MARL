"""CARLA-free tests for the selector training-data schema and target gate."""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts.milestone9.selector_training_data import (
    SelectorTrainingDataset,
    collect_training_state,
    make_record,
    marginal_team_return,
    validate_pair_receipt,
)


def _candidate(actor_id, x):
    return {"actor_id": actor_id, "x": x, "y": 0.0, "vx": 1.0, "vy": 0.0, "yaw": 0.0}


def _dataset(path):
    return SelectorTrainingDataset(path, training_seeds=[11, 12], evaluation_seeds=[71, 72])


def _receipt(randomness="state-004-common-rng-v1", horizon=20):
    return {
        "with_run_id": "pair-1-with-candidate",
        "without_run_id": "pair-1-without-candidate",
        "initial_state_sha256": "a" * 64,
        "scenario_sha256": "b" * 64,
        "controller_sha256": "c" * 64,
        "controlled_randomness_sha256": randomness,
        "fixed_horizon_steps": horizon,
        "with_horizon_steps": horizon,
        "without_horizon_steps": horizon,
        "team_reward_source": "env_step_info.team_reward",
        "evaluation_data_used": False,
    }


def test_marginal_team_return_uses_paired_team_reward_difference():
    assert marginal_team_return(4.25, 3.0) == 1.25
    assert marginal_team_return(2.0, 5.0) == -3.0
    with pytest.raises(ValueError, match="finite"):
        marginal_team_return(float("nan"), 1.0)


def test_deterministic_collection_schema_and_provenance_hash(tmp_path):
    path = tmp_path / "selector_training.jsonl"
    dataset = _dataset(path)
    scenario = {"scenario_id": "train-town03-a", "scenario_seed": 11, "episode_index": 2}
    state = {"state_id": "state-004", "timestep": 4, "ego_id": "cav_0"}
    candidates = [_candidate(9, 9.0), _candidate(3, 3.0)]
    returns = {3: (8.0, 7.0), 9: (4.0, 7.0)}
    records = collect_training_state(
        scenario=scenario, state=state, candidates=candidates,
        paired_team_returns=returns, source_episode="train-episode-2",
        split="training", controller_id="frozen-heuristic-v1",
        randomness_id="state-004-common-rng-v1", pair_receipt=_receipt(), dataset=dataset,
    )
    assert [row.candidate_id for row in records] == ["3", "9"]
    manifest = dataset.write({
        "collector": "external-matched-rollout-adapter-v1",
        "controller": "frozen-heuristic-v1",
        "scenario_source": "dedicated-training-scenarios-v1",
        "randomness_control": "state-004-common-rng-v1",
        "created_utc": "2026-11-29T00:00:00Z",
        "evaluation_data_used": False,
    })
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["candidate_id"] for row in rows] == ["3", "9"]
    assert rows[0]["schema_version"] == 1
    assert rows[0]["target_definition"] == "marginal_team_return_with_candidate_minus_without_candidate"
    assert rows[0]["target"] == 1.0
    assert rows[1]["target"] == -3.0
    assert rows[0]["source_episode"] == "train-episode-2"
    assert rows[0]["scenario_seed"] == 11 and rows[0]["evaluation_data_used"] is False
    assert manifest["record_count"] == 2
    assert manifest["dataset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    persisted = json.loads(path.with_suffix(".jsonl.provenance.json").read_text(encoding="utf-8"))
    assert persisted["evaluation_seeds"] == [71, 72]
    assert persisted["provenance"]["evaluation_data_used"] is False


def test_evaluation_seeds_and_evaluation_episode_sources_are_excluded(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        SelectorTrainingDataset(tmp_path / "x.jsonl", training_seeds=[7], evaluation_seeds=[7])
    dataset = _dataset(tmp_path / "x.jsonl")
    with pytest.raises(ValueError, match="evaluation data"):
        make_record(
            scenario_id="eval", scenario_seed=71, episode_index=0,
            training_state_id="state", timestep=0, ego_id="ego", candidate=_candidate(4, 2.0),
            with_candidate_team_return=1.0, without_candidate_team_return=0.0,
            source_episode="evaluation-episode", split="evaluation",
            controller_id="frozen", randomness_id="matched", pair_receipt=_receipt("matched"), evaluation_data_used=True,
        )
    # A non-evaluation record cannot smuggle an evaluation seed into training.
    row = make_record(
        scenario_id="train", scenario_seed=71, episode_index=0,
        training_state_id="state", timestep=0, ego_id="ego", candidate=_candidate(4, 2.0),
        with_candidate_team_return=1.0, without_candidate_team_return=0.0,
        source_episode="claimed-training", split="training", controller_id="frozen",
        randomness_id="matched", pair_receipt=_receipt("matched"),
    )
    with pytest.raises(ValueError, match="training-seed"):
        dataset.add(row)


def test_collection_rejects_missing_counterfactuals_and_false_provenance(tmp_path):
    dataset = _dataset(tmp_path / "x.jsonl")
    with pytest.raises(ValueError, match="missing paired"):
        collect_training_state(
            scenario={"scenario_id": "train", "scenario_seed": 11, "episode_index": 0},
            state={"state_id": "s", "timestep": 0, "ego_id": "ego"},
            candidates=[_candidate(1, 1.0)], paired_team_returns={},
            source_episode="train-0", split="training", controller_id="frozen",
            randomness_id="shared", pair_receipt=_receipt("shared"), dataset=dataset,
        )
    with pytest.raises(ValueError, match="evaluation_data_used=false"):
        dataset.write({
            "collector": "x", "controller": "x", "scenario_source": "x",
            "randomness_control": "x", "created_utc": "now", "evaluation_data_used": True,
        })


def test_pair_receipt_enforces_integrity_and_fixed_horizon():
    assert validate_pair_receipt(_receipt())['fixed_horizon_steps'] == 20
    with pytest.raises(ValueError, match="fixed horizon"):
        validate_pair_receipt({**_receipt(), "without_horizon_steps": 19})
    with pytest.raises(ValueError, match="evaluation data"):
        validate_pair_receipt({**_receipt(), "evaluation_data_used": True})
    with pytest.raises(ValueError, match="distinct run"):
        validate_pair_receipt({**_receipt(), "without_run_id": "pair-1-with-candidate"})
