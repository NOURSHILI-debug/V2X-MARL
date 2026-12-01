"""End-to-end CARLA-free proof of the V2X selection-to-policy path."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from envs.obs_builder import CAND, EGO, MASK, OBS_DIM, ROUTE, build_observation
from envs.v2x_adapter import received_to_candidates
from envs.v2x_channel import ReceivedMessage
from grouping import LearnedSelector, NearestSelector, RandomSelector, make_selector
from scripts.milestone9.config import LearnedSelectorConfig, Milestone9Config
from scripts.milestone9.run_paired import _load_learned_selector, create_env


def _ego():
    return {
        "actor_id": 100,
        "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "yaw": 0.0,
        "speed": 4.0, "longitudinal_accel": 0.0, "heading_error": 0.0,
        "lateral_offset": 0.0, "lane_width": 4.0, "lane_index": 0.0,
        "lane_count": 2.0, "distance_to_goal": 20.0, "progress_fraction": 0.2,
    }


def _route():
    return {
        "next_waypoint_x": 10.0, "next_waypoint_y": 0.0,
        "speed_limit": 15.0, "at_intersection": False,
        "traffic_light_state": "none", "distance_to_next": 10.0,
    }


def _candidate_block(observation):
    return observation[EGO + ROUTE : EGO + ROUTE + CAND].reshape(6, 6)


def test_v2x_candidates_selection_changes_the_policy_input():
    """A different selected identity produces different 36-D candidate values."""
    ego = _ego()
    received = [
        ReceivedMessage(101, 0, np.array([3.0, 0.0, 0.2, 0.0, 0.0, 0.0])),
        ReceivedMessage(102, 0, np.array([8.0, 1.0, 1.0, 0.0, 0.2, 0.0])),
        ReceivedMessage(103, 0, np.array([20.0, -2.0, -0.5, 0.0, -0.1, 0.0])),
        ReceivedMessage(104, 0, np.array([35.0, 3.0, 0.7, 0.0, 0.4, 0.0])),
    ]
    pool = received_to_candidates(received, ego)

    nearest = NearestSelector().select(pool, k=2, ego=ego)
    # This seed samples input positions 0 and 2, deliberately different from
    # nearest's positions 0 and 1.
    random = RandomSelector().select(pool, k=2, ego=ego, rng=np.random.default_rng(0))
    assert nearest.ids == (101, 102)
    assert random.ids == (101, 103)

    action_mask = np.ones(MASK, dtype=bool)
    nearest_obs = build_observation(ego, _route(), nearest.selected_records(), action_mask)
    random_obs = build_observation(ego, _route(), random.selected_records(), action_mask)

    for observation in (nearest_obs, random_obs):
        assert observation.shape == (OBS_DIM,) == (56,)
        assert np.isfinite(observation).all()
    # Ego, route, and action-mask contract fields stay fixed. The candidate
    # section changes because the selected V2X record changed.
    assert np.array_equal(nearest_obs[: EGO + ROUTE], random_obs[: EGO + ROUTE])
    assert np.array_equal(nearest_obs[-MASK:], random_obs[-MASK:])
    assert not np.array_equal(_candidate_block(nearest_obs), _candidate_block(random_obs))
    assert not np.array_equal(nearest_obs, random_obs)


def test_learned_checkpoint_load_hash_provenance_and_determinism(tmp_path):
    pool = received_to_candidates([
        ReceivedMessage(1, 0, np.array([3.0, 0.0, 0.2, 0.0, 0.0, 0.0])),
        ReceivedMessage(2, 0, np.array([8.0, 1.0, 1.0, 0.0, 0.2, 0.0])),
    ], _ego())
    fitted = LearnedSelector().fit([pool], [[2.0, 0.0]], egos=[_ego()])
    checkpoint = tmp_path / "selector.npz"
    fitted.save(checkpoint)
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"status": "trained", "evaluation_data_used": False, "training_data": "independent labeled dataset"}), encoding="utf-8")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    cfg = Milestone9Config(
        strategies=("nearest_k", "random_k", "learned_k"),
        learned_selector=LearnedSelectorConfig(str(checkpoint), digest(checkpoint), str(provenance), digest(provenance)),
    ).validate()

    loaded, identity = _load_learned_selector(cfg)
    assert identity["checkpoint_sha256"] == digest(checkpoint)
    assert loaded.select(pool, 2, ego=_ego()).ids == fitted.select(pool, 2, ego=_ego()).ids
    assert make_selector("learned_k", learned_selector=loaded) is loaded


def test_learned_checkpoint_rejects_missing_bad_hash_and_untrained_provenance(tmp_path):
    cfg = Milestone9Config(
        strategies=("nearest_k", "random_k", "learned_k"),
        learned_selector=LearnedSelectorConfig("absent.npz", "0" * 64, "absent.json", "0" * 64),
    ).validate()
    with pytest.raises(FileNotFoundError):
        _load_learned_selector(cfg)

    checkpoint = tmp_path / "selector.npz"
    fitted = LearnedSelector().fit([[{"actor_id": 1, "x": 1.0, "y": 0.0}]], [[1.0]])
    fitted.save(checkpoint)
    provenance = tmp_path / "provenance.json"
    provenance.write_text('{"status":"untrained","evaluation_data_used":false}', encoding="utf-8")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    bad_hash_cfg = Milestone9Config(
        strategies=("nearest_k", "random_k", "learned_k"),
        learned_selector=LearnedSelectorConfig(str(checkpoint), "0" * 64, str(provenance), digest(provenance)),
    ).validate()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_learned_selector(bad_hash_cfg)

    untrained_cfg = Milestone9Config(
        strategies=("nearest_k", "random_k", "learned_k"),
        learned_selector=LearnedSelectorConfig(str(checkpoint), digest(checkpoint), str(provenance), digest(provenance)),
    ).validate()
    with pytest.raises(ValueError, match="provenance"):
        _load_learned_selector(untrained_cfg)


def test_learned_factory_requires_explicit_checkpoint_and_baselines_unchanged():
    with pytest.raises(ValueError, match="explicitly loaded"):
        make_selector("learned_k")
    pool = [{"actor_id": 1, "x": 1.0, "y": 0.0}, {"actor_id": 2, "x": 2.0, "y": 0.0}]
    assert NearestSelector().select(pool, 1).ids == (1,)
    assert RandomSelector().select(pool, 1, rng=np.random.default_rng(4)).ids == (2,)


def test_paired_runner_routes_all_grouping_variants_through_one_env_contract(monkeypatch):
    from types import SimpleNamespace
    import sys

    calls = []

    class FakeEnv:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(sys.modules, "envs.carla_env", SimpleNamespace(CarlaMultiAgentEnv=FakeEnv))
    cfg = Milestone9Config(
        strategies=("learned_k", "fixed_radius_k", "random_k"),
        learned_selector=LearnedSelectorConfig("frozen.npz", "a" * 64, "train.json", "b" * 64),
    ).validate()
    learned = LearnedSelector().fit([[{"actor_id": 9, "x": 3.0, "y": 0.0}]], [[1.0]])
    for strategy in cfg.strategies:
        create_env(
            cfg, strategy, 7, 70, 700,
            learned_selector_override=learned if strategy == "learned_k" else None,
        )
    assert [call["selection_mode"] for call in calls] == list(cfg.strategies)
    assert {call["selection_k"] for call in calls} == {2}
    assert {call["selection_radius_m"] for call in calls} == {25.0}
    assert {call["candidate_source"] for call in calls} == {cfg.environment.candidate_source}
    assert calls[0]["learned_selector"] is learned
    assert calls[1]["learned_selector"] is None
    assert calls[2]["learned_selector"] is None
