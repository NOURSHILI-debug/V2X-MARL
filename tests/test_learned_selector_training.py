"""CARLA-free tests for offline episodic selector optimization."""

from __future__ import annotations

import json

import numpy as np
import pytest

from grouping import LearnedSelector
from scripts.milestone9.train_learned_selector import (
    SelectorTrainingConfig,
    aggregate_returns,
    train,
    _write_json_integrity,
)


def _config(tmp_path, **changes):
    values = dict(
        training_seeds=(11, 12), validation_seeds=(21,), evaluation_seeds=(31,),
        repeats_per_seed=1, generations=2, population_size=4, sigma=0.2,
        learning_rate=0.1, optimizer_seed=8, max_retries=1,
        min_valid_fraction=0.5, selection_k=2,
        checkpoint_path=str(tmp_path / "selector.npz"),
        trace_path=str(tmp_path / "trace.jsonl"),
        provenance_path=str(tmp_path / "provenance.json"),
    )
    values.update(changes)
    return SelectorTrainingConfig(**values)


def _evaluator(**kwargs):
    assert kwargs["split"] in ("training", "validation")
    assert kwargs["selection_k"] == 2
    # Deterministic mock episode return with a unique optimum near this vector.
    weights = np.asarray(kwargs["weights"])
    return {"status": "success", "complete": True,
            "team_reward_total": float(10.0 - np.sum((weights - 0.25) ** 2))}


def test_optimizer_is_seeded_and_preserves_fixed_k(tmp_path):
    first_config = _config(tmp_path / "a")
    second_config = _config(tmp_path / "b")
    first = train(first_config, _evaluator)
    second = train(second_config, _evaluator)
    assert first["selected_vector_id"] == second["selected_vector_id"]
    selector_a = LearnedSelector.load(first["checkpoint_path"])
    selector_b = LearnedSelector.load(second["checkpoint_path"])
    assert np.array_equal(selector_a.weights, selector_b.weights)
    pool = [{"actor_id": i, "x": float(i), "y": 0.0} for i in range(4)]
    assert selector_a.select(pool, k=2).selected_count == 2
    provenance = json.loads((tmp_path / "a" / "provenance.json").read_text())
    assert provenance["selection_k"] == 2
    assert provenance["evaluation_data_used"] is False
    assert provenance["evaluation_seeds_reserved_unused"] == [31]


def test_return_aggregation_reports_spread_count_and_exclusions():
    result = aggregate_returns([
        {"status": "success", "complete": True, "team_reward_total": 2.0},
        {"status": "success", "complete": True, "team_reward_total": 4.0},
        {"status": "failed", "complete": False, "team_reward_total": None, "seed": 9},
    ])
    assert result["mean"] == 3.0
    assert result["std"] == pytest.approx(np.std([2.0, 4.0], ddof=1))
    assert result["valid_episode_count"] == 2
    assert result["requested_episode_count"] == 3
    assert result["attempt_count"] == 3
    assert len(result["exclusions"]) == 1


def test_bounded_retry_is_recorded_and_exhausted_failure_excluded(tmp_path):
    attempts = {}

    def evaluator(**kwargs):
        key = (kwargs["vector_id"], kwargs["split"], kwargs["seed"], kwargs["repeat"])
        attempts[key] = attempts.get(key, 0) + 1
        if kwargs["split"] == "training" and kwargs["seed"] == 12:
            return {"status": "failed", "complete": False, "failure_reason": "persistent injected failure"}
        if kwargs["attempt"] == 0:
            return {"status": "failed", "complete": False, "failure_reason": "injected"}
        return {"status": "success", "complete": True, "team_reward_total": 1.0}

    result = train(_config(tmp_path, generations=1, min_valid_fraction=0.5), evaluator)
    trace = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert result["selected_vector_id"].startswith("validation-center")
    assert any(row["attempt"] == 1 and row["status"] == "success" for row in trace)
    assert all(row["attempt"] <= 1 for row in trace)
    assert len(attempts) > 0
    provenance = json.loads((tmp_path / "provenance.json").read_text())
    assert any(
        generation["valid_episode_count"] == 1 and generation["exclusions"]
        for generation in provenance["training_generations"]
    )


def test_seed_partitions_and_resume_config_integrity(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        _config(tmp_path, evaluation_seeds=(12,)).validate()
    with pytest.raises(ValueError, match="duplicates"):
        _config(tmp_path, training_seeds=(11, 11)).validate()

    resume = tmp_path / "resume.json"
    _write_json_integrity(resume, {"config_sha256": "wrong", "feature_dim": 7,
                                   "selection_k": 2, "center": [0.0] * 7,
                                   "next_generation": 0, "rng_state": {},
                                   "centers": [[0.0] * 7], "generation_records": [], "trace": []})
    with pytest.raises(ValueError, match="config hash mismatch"):
        train(_config(tmp_path), _evaluator, resume_path=resume)
    corrupted = json.loads(resume.read_text())
    corrupted["center"][0] = 4.0
    resume.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity hash mismatch"):
        train(_config(tmp_path), _evaluator, resume_path=resume)


def test_optimizer_never_passes_evaluation_split_to_evaluator(tmp_path):
    seen = set()

    def evaluator(**kwargs):
        seen.add(kwargs["split"])
        return _evaluator(**kwargs)

    train(_config(tmp_path), evaluator)
    assert seen == {"training", "validation"}
    assert "evaluation" not in seen
