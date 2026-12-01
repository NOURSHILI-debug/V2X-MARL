from __future__ import annotations

import json
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.milestone9.config import Milestone9Config, default_config
from scripts.milestone9.logging import ExperimentLayout
from envs.obs_builder import CAND, CAND_FEATURES, EGO, MASK, OBS_DIM, ROUTE, build_observation
from grouping import NearestSelector
from scripts.milestone9.run_paired import (
    _episode_ended,
    _candidate_slot_actor_ids,
    _extract_observation_summary,
    collect_initial_scenario,
    run_episode,
    run_paired_experiment,
)


class FakeLocation:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class FakeRotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch = float(pitch)
        self.yaw = float(yaw)
        self.roll = float(roll)


class FakeTransform:
    def __init__(self, x=0.0, y=0.0, z=0.0, pitch=0.0, yaw=0.0, roll=0.0):
        self.location = FakeLocation(x, y, z)
        self.rotation = FakeRotation(pitch, yaw, roll)


class FakeVelocity:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class FakeActor:
    def __init__(self, actor_id, type_id, x=0.0, y=0.0, z=0.0, yaw=0.0):
        self.id = actor_id
        self.type_id = type_id
        self._tf = FakeTransform(x=x, y=y, z=z, yaw=yaw)
        self._vel = FakeVelocity(0.0, 0.0, 0.0)
        self.attributes = {}

    def get_transform(self):
        return self._tf

    def get_velocity(self):
        return self._vel


class FakeActorList(list):
    def filter(self, pattern):
        if pattern == "vehicle.*":
            return FakeActorList([a for a in self if str(getattr(a, "type_id", "")).startswith("vehicle")])
        if pattern == "traffic.traffic_light*":
            return FakeActorList([a for a in self if str(getattr(a, "type_id", "")).startswith("traffic.traffic_light")])
        return FakeActorList(self)


class FakeMap:
    name = "Carla/Maps/Town03"


class FakeSettings:
    synchronous_mode = True
    fixed_delta_seconds = 0.05
    no_rendering_mode = False


class FakeWeather:
    cloudiness = 10.0
    precipitation = 0.0
    precipitation_deposits = 0.0
    wind_intensity = 0.0
    sun_azimuth_angle = 0.0
    sun_altitude_angle = 45.0
    fog_density = 0.0
    fog_distance = 0.0
    wetness = 0.0


class FakeWorld:
    def get_map(self):
        return FakeMap()

    def get_settings(self):
        return FakeSettings()

    def get_weather(self):
        return FakeWeather()

    def get_actors(self):
        return FakeActorList([
            FakeActor(101, "vehicle.tesla.model3", x=1.0, y=2.0),
            FakeActor(102, "vehicle.tesla.model3", x=3.0, y=2.0),
            FakeActor(201, "traffic.traffic_light", x=20.0, y=0.0),
        ])


class FakeEnv:
    def __init__(self, *, close_raises=None, reset_raises=None, step_raises=None, route_applied=True):
        self.agents = ["cav_0", "cav_1"]
        self.max_steps = 300
        self.vehicles = {
            "cav_0": FakeActor(101, "vehicle.tesla.model3", x=1.0, y=2.0),
            "cav_1": FakeActor(102, "vehicle.tesla.model3", x=3.0, y=2.0),
        }
        self.goal = {"cav_0": FakeLocation(10, 2), "cav_1": FakeLocation(12, 2)}
        self.route = {
            "cav_0": [FakeLocation(1, 2, 0), FakeLocation(10, 2, 0)],
            "cav_1": [FakeLocation(3, 2, 0), FakeLocation(12, 2, 0)],
        }
        self.world = FakeWorld()
        self.town = "Town03"
        self._close_raises = close_raises
        self._reset_raises = reset_raises
        self._step_raises = step_raises
        self._route_applied = route_applied
        self._step_count = 0

    def reset(self, seed=None):
        if self._reset_raises:
            raise self._reset_raises
        obs = {aid: np.zeros(56, dtype=np.float32) for aid in self.agents}
        info = {
            "seed": seed,
            "town": "Town03",
            "spawn_mode": "cluster",
            "spawn_cluster_max_distance": 45.0,
            "route_applied": bool(self._route_applied),
            "per_agent": {aid: {"route_applied": bool(self._route_applied)} for aid in self.agents},
        }
        return obs, info

    def action_masks(self):
        return {aid: np.ones(6, dtype=bool) for aid in self.agents}

    def step(self, actions):
        if self._step_raises:
            raise self._step_raises
        self._step_count += 1
        obs = {aid: np.zeros(56, dtype=np.float32) for aid in self.agents}
        rewards = {aid: 0.0 for aid in self.agents}
        terminated = {aid: True for aid in self.agents}
        truncated = {aid: False for aid in self.agents}
        info = {
            "steps": self._step_count,
            "success": True,
            "collision": False,
            "off_road": False,
            "stuck": False,
            "team_reward": 0.0,
            "min_ttc": 10.0,
            "jerk": 0.0,
            "per_agent": {
                aid: {
                    "goal_reached": True,
                    "arrival_step": self._step_count,
                    "collision": False,
                    "off_road": False,
                    "stuck": False,
                    "selection": {
                        "selected_ids": [1],
                        "selected_scores": [2.5],
                        "pool_size": 1,
                        "selected_count": 1,
                        "missing_slots": 1,
                    },
                    "v2x_received": {"count": 1, "sender_ids": [1], "ages": [0]},
                }
                for aid in self.agents
            },
        }
        return obs, rewards, terminated, truncated, info

    def close(self):
        if self._close_raises:
            raise self._close_raises


class FakeController:
    def act(self, obs, action_mask=None):
        return 0


def _team_frame(*, new_goals=None, team_terminated=False, team_truncated=False,
                success=False, collision=False, off_road=False, stuck=False,
                arrival_steps=None):
    return {"new_goals": new_goals or {}, "team_terminated": team_terminated,
        "team_truncated": team_truncated, "success": success,
        "collision": collision, "off_road": off_road, "stuck": stuck,
        "arrival_steps": arrival_steps or {}}


class SequencedTeamBoundaryEnv(FakeEnv):
    """Fake CARLA API exposing per-agent completion before a shared boundary."""

    def __init__(self, frames, *, max_steps=300, **kwargs):
        super().__init__(**kwargs)
        self.agents = ["cav_0", "cav_1", "cav_2", "cav_3"]
        self.max_steps = max_steps
        self.frames = list(frames)
        self.close_calls = 0
        self.reached = {agent: False for agent in self.agents}
        for index, agent in enumerate(self.agents[2:], start=2):
            self.vehicles[agent] = FakeActor(100 + index, "vehicle.tesla.model3", x=index, y=2)
            self.goal[agent] = FakeLocation(10 + index, 2)
            self.route[agent] = [FakeLocation(index, 2), FakeLocation(10 + index, 2)]

    def reset(self, seed=None):
        obs = {aid: np.zeros(56, dtype=np.float32) for aid in self.agents}
        per_agent = {aid: {"route_applied": True} for aid in self.agents}
        return obs, {"seed": seed, "town": "Town03", "spawn_mode": "cluster",
            "spawn_cluster_max_distance": 45.0, "route_applied": True, "per_agent": per_agent}

    def step(self, actions):
        frame = self.frames[self._step_count]
        self._step_count += 1
        self.reached.update(frame.get("new_goals", {}))
        terminated = {aid: bool(self.reached[aid] or frame.get("team_terminated", False))
                      for aid in self.agents}
        truncated = {aid: bool(frame.get("team_truncated", False)) for aid in self.agents}
        info = {"steps": self._step_count, "team_reward": 1.0,
            "success": bool(frame.get("success", False)),
            "collision": bool(frame.get("collision", False)),
            "off_road": bool(frame.get("off_road", False)),
            "stuck": bool(frame.get("stuck", False)),
            "per_agent": {aid: {"goal_reached": self.reached[aid],
                "arrival_step": frame.get("arrival_steps", {}).get(aid),
                "route_applied": True} for aid in self.agents}}
        return ({aid: np.zeros(56, dtype=np.float32) for aid in self.agents},
                {aid: 0.0 for aid in self.agents}, terminated, truncated, info)

    def close(self):
        self.close_calls += 1
        super().close()


def test_observation_summary_uses_the_contract_candidate_slice_and_preserves_all_slots():
    """Regression for the historical [12:48] logging slice (actual is [14:50])."""
    ego = {
        "actor_id": 100, "x": 0.0, "y": 0.0, "vx": 1.0, "vy": -2.0, "yaw": 0.0,
        "speed": 3.0, "longitudinal_accel": 0.0, "heading_error": 0.0,
        "lateral_offset": 0.0, "lane_width": 3.5, "lane_index": 0.0,
        "lane_count": 1.0, "distance_to_goal": 20.0, "progress_fraction": 0.2,
    }
    route = {
        "next_waypoint_x": 10.0, "next_waypoint_y": 0.0, "speed_limit": 15.0,
        "at_intersection": False, "traffic_light_state": "none", "distance_to_next": 10.0,
    }
    selected = [
        {"actor_id": 101, "x": 10.0, "y": 5.0, "vx": 4.0, "vy": 1.0, "yaw": 0.5, "valid": True},
        {"actor_id": 102, "x": -5.0, "y": 0.0, "vx": 1.0, "vy": -2.0, "yaw": -0.25, "valid": True},
    ]
    obs = build_observation(ego, route, selected, np.ones(MASK, dtype=bool))
    summary = _extract_observation_summary(obs)
    expected = obs[EGO + ROUTE:EGO + ROUTE + CAND].reshape(6, CAND_FEATURES)

    assert obs.shape == (OBS_DIM,) == (56,)
    assert np.isfinite(obs).all()
    assert summary["available"] is True
    assert summary["finite"] is True
    assert summary["obs_dim"] == OBS_DIM
    assert (summary["candidate_block_start"], summary["candidate_block_stop"]) == (14, 50)
    np.testing.assert_allclose(np.asarray(summary["candidate_block"], dtype=np.float32), expected)
    assert summary["valid_candidate_count_obs"] == 2
    # The builder preserves the selected records but emits slots in its frozen
    # distance/actor-id order, so actor 102 (5 m away) is slot zero.
    positions = summary["selected_relative_positions_m"]
    assert len(positions) == 2
    assert positions[0] == pytest.approx(
        {"rel_x_m": -5.0, "rel_y_m": 0.0, "rel_vx_mps": 0.0, "rel_vy_mps": 0.0}
    )
    assert positions[1] == pytest.approx(
        {"rel_x_m": 10.0, "rel_y_m": 5.0, "rel_vx_mps": 3.0, "rel_vy_mps": 3.0}
    )
    assert np.array_equal(expected[2:], np.zeros((4, CAND_FEATURES), dtype=np.float32))


def test_candidate_slot_identity_trace_matches_builder_order_and_padding():
    ego_location = FakeLocation(0.0, 0.0)
    selected = [
        {"actor_id": 30, "x": 10.0, "y": 0.0, "valid": True},
        {"actor_id": 20, "x": 5.0, "y": 0.0, "valid": True},
    ]
    slots = _candidate_slot_actor_ids(selected, ego_location)
    assert slots == [20, 30, None, None, None, None]

    # The logger carries the six IDs beside the same 36 values used by policy.
    obs = build_observation(
        {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "yaw": 0.0},
        {"next_waypoint_x": 1.0, "next_waypoint_y": 0.0, "speed_limit": 1.0},
        selected,
        np.ones(MASK, dtype=bool),
    )
    summary = _extract_observation_summary(obs, candidate_slot_actor_ids=slots)
    assert summary["candidate_slot_actor_ids"] == slots
    assert summary["valid_candidate_count_obs"] == 2


def _patch_runtime(monkeypatch, env_factory):
    monkeypatch.setattr("scripts.milestone9.run_paired.create_env", env_factory)
    monkeypatch.setattr("scripts.milestone9.run_paired.build_controller", lambda cfg: FakeController())


def test_runner_does_not_end_for_one_agent_goal_while_three_remain_active():
    terminated = {"cav_0": True, "cav_1": False, "cav_2": False, "cav_3": False}
    assert not _episode_ended(terminated, {aid: False for aid in terminated},
        {"success": False, "off_road": True,
         "per_agent": {"cav_0": {"goal_reached": True, "off_road": True}}})


def test_run_episode_tracks_goals_at_different_steps_until_team_termination(monkeypatch):
    env = SequencedTeamBoundaryEnv([
        _team_frame(new_goals={"cav_0": True}, arrival_steps={"cav_0": 1}),
        _team_frame(new_goals={"cav_1": True}, arrival_steps={"cav_0": 1, "cav_1": 2}),
        _team_frame(new_goals={"cav_2": True, "cav_3": True}, team_terminated=True,
            success=True, arrival_steps={"cav_0": 1, "cav_1": 2, "cav_2": 3, "cav_3": 3}),
    ])
    _patch_runtime(monkeypatch, lambda *args, **kwargs: env)
    result = run_episode(default_config(), experiment_id="termination_sequence", scenario_seed=17,
        episode_index=0, strategy="nearest_k", controller=FakeController())
    assert result["step_log_count"] == 12
    assert result["arrival_steps"] == {"cav_0": 1, "cav_1": 2, "cav_2": 3, "cav_3": 3}
    assert result["termination"]["team_terminated"] is True
    assert result["termination"]["success"] is True
    assert result["per_agent_final"]["cav_0"]["goal_reached"] is True
    assert result["lifecycle"]["cleanup_status"] == "success"
    assert env.close_calls == 1


def test_run_episode_ends_on_shared_team_termination_and_cleans_up(monkeypatch):
    env = SequencedTeamBoundaryEnv([
        _team_frame(team_terminated=True, collision=True),
        _team_frame(),
    ])
    _patch_runtime(monkeypatch, lambda *args, **kwargs: env)
    result = run_episode(default_config(), experiment_id="termination_collision", scenario_seed=18,
        episode_index=0, strategy="nearest_k", controller=FakeController())
    assert result["termination"]["steps"] == 1
    assert result["termination"]["team_terminated"] is True
    assert result["termination"]["collision"] is True
    assert result["lifecycle"]["cleanup_status"] == "success"
    assert env.close_calls == 1


def test_run_episode_ends_on_shared_truncation_and_cleans_up(monkeypatch):
    env = SequencedTeamBoundaryEnv([
        _team_frame(new_goals={"cav_0": True}, arrival_steps={"cav_0": 1}),
        _team_frame(team_truncated=True),
    ], max_steps=2)
    _patch_runtime(monkeypatch, lambda *args, **kwargs: env)
    result = run_episode(default_config(), experiment_id="termination_timeout", scenario_seed=19,
        episode_index=0, strategy="nearest_k", controller=FakeController())
    assert result["termination"]["steps"] == 2
    assert result["termination"]["team_truncated"] is True
    assert result["termination"]["timeout"] is True
    assert result["per_agent_final"]["cav_0"]["goal_reached"] is True
    assert result["lifecycle"]["cleanup_status"] == "success"
    assert env.close_calls == 1


def test_run_episode_cleans_up_after_step_exception_and_records_unverified_isolation(monkeypatch):
    class CleanupReportEnv(SequencedTeamBoundaryEnv):
        def step(self, actions):
            raise RuntimeError("step failed")

        def close(self):
            self.close_calls += 1
            return {"cleanup_status": "unverified", "isolation_verified": False,
                    "errors": ["actor absence query failed"]}

    env = CleanupReportEnv([_team_frame()])
    _patch_runtime(monkeypatch, lambda *args, **kwargs: env)
    result = run_episode(default_config(), experiment_id="termination_exception", scenario_seed=21,
        episode_index=0, strategy="nearest_k", controller=FakeController())
    assert result["execution_status"] == "failed"
    assert "step failed" in result["failure_reason"]
    assert result["lifecycle"]["cleanup_diagnostics"]["errors"] == ["actor absence query failed"]
    assert result["lifecycle"]["live_carla_isolation_verified"] is False
    assert env.close_calls == 1


def test_run_episode_marks_missing_shared_boundary_as_failure_and_cleans_up(monkeypatch):
    env = SequencedTeamBoundaryEnv([_team_frame()], max_steps=1)
    _patch_runtime(monkeypatch, lambda *args, **kwargs: env)
    result = run_episode(default_config(), experiment_id="termination_missing", scenario_seed=20,
        episode_index=0, strategy="nearest_k", controller=FakeController())
    assert result["execution_status"] == "failed"
    assert "without a shared team termination or truncation" in result["failure_reason"]
    assert result["termination"] == {"ended": False}
    assert result["lifecycle"]["cleanup_status"] == "success"
    assert env.close_calls == 1


def test_initial_scenario_serializes_location_goals_without_orientation():
    env = FakeEnv()
    _, reset_info = env.reset(seed=7)
    snapshot = collect_initial_scenario(env, reset_info)
    assert snapshot["initial_state"]["cav_0"]["destination"] == {"x": 10.0, "y": 2.0, "z": 0.0}
    assert snapshot["initial_state"]["cav_0"]["destination_orientation"] is None
    assert snapshot["controlled_agents"]["cav_0"]["destination"] == {"x": 10.0, "y": 2.0, "z": 0.0}


def test_initial_scenario_preserves_transform_goal_orientation():
    env = FakeEnv()
    env.goal["cav_0"] = FakeTransform(x=10, y=2, yaw=45)
    _, reset_info = env.reset(seed=7)
    snapshot = collect_initial_scenario(env, reset_info)
    assert snapshot["initial_state"]["cav_0"]["destination_orientation"] == {
        "pitch": 0.0, "yaw": 45.0, "roll": 0.0
    }


def test_run_episode_passes_environment_mask_as_action_mask(monkeypatch):
    class RecordingController:
        def __init__(self):
            self.masks = []

        def act(self, obs, action_mask=None):
            self.masks.append(action_mask)
            return 0

    controller = RecordingController()
    monkeypatch.setattr(
        "scripts.milestone9.run_paired.create_env", lambda *args, **kwargs: FakeEnv()
    )
    result = run_episode(
        default_config(),
        experiment_id="in_memory_mask_contract",
        scenario_seed=7,
        episode_index=0,
        strategy="nearest_k",
        controller=controller,
        layout=None,
    )
    assert result["execution_status"] == "success"
    assert len(controller.masks) == 2
    assert all(np.array_equal(mask, np.ones(6, dtype=bool)) for mask in controller.masks)


def test_cleanup_failure_invalidates_episode_and_pair(tmp_path: Path, monkeypatch):
    cfg = default_config()
    _patch_runtime(monkeypatch, lambda *a, **k: FakeEnv(close_raises=RuntimeError("destroy failed")))
    layout = ExperimentLayout(tmp_path / "results", "exp_cleanup")
    summary = run_paired_experiment(
        cfg,
        experiment_id="exp_cleanup",
        results_root=tmp_path / "results",
        pairs=[(7, 0)],
        layout=layout,
    )
    assert summary["pairs_valid_for_analysis"] == 0
    assert summary["all_pairs_valid_for_analysis"] is False
    ep = next(e for e in summary["pairs"][0]["episodes"].values())
    assert ep["execution_status"] == "failed"
    # manifest should record failed/incomplete-safe final state (not completed-success)
    manifest = json.loads((layout.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] in ("failed", "incomplete")


def test_reset_failure_invalidates_episode_and_pair(tmp_path: Path, monkeypatch):
    cfg = default_config()
    _patch_runtime(monkeypatch, lambda *a, **k: FakeEnv(reset_raises=RuntimeError("reset boom")))
    layout = ExperimentLayout(tmp_path / "results", "exp_reset")
    summary = run_paired_experiment(
        cfg,
        experiment_id="exp_reset",
        results_root=tmp_path / "results",
        pairs=[(7, 0)],
        layout=layout,
    )
    assert summary["pairs_valid_for_analysis"] == 0
    assert summary["all_pairs_processed"] is True
    manifest = json.loads((layout.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"


def test_route_invalid_in_reset_info_invalidates_episode(tmp_path: Path, monkeypatch):
    cfg = default_config()
    _patch_runtime(monkeypatch, lambda *a, **k: FakeEnv(route_applied=False))
    layout = ExperimentLayout(tmp_path / "results", "exp_route")
    summary = run_paired_experiment(
        cfg,
        experiment_id="exp_route",
        results_root=tmp_path / "results",
        pairs=[(7, 0)],
        layout=layout,
    )
    assert summary["pairs_valid_for_analysis"] == 0
    pair = summary["pairs"][0]
    assert pair["valid_for_analysis"] is False
    manifest = json.loads((layout.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"


def test_successful_mocked_episodes_do_not_pass_live_isolation_pair_gate(tmp_path: Path, monkeypatch):
    cfg = default_config()
    _patch_runtime(monkeypatch, lambda *a, **k: FakeEnv())
    layout = ExperimentLayout(tmp_path / "results", "exp_ok")
    summary = run_paired_experiment(
        cfg,
        experiment_id="exp_ok",
        results_root=tmp_path / "results",
        pairs=[(7, 0)],
        layout=layout,
    )
    assert summary["pairs_valid_for_analysis"] == 0
    assert summary["all_pairs_valid_for_analysis"] is False
    manifest = json.loads((layout.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    # episode artifacts preserved
    ep_files = list((layout.paths["episodes"]).glob("*.json"))
    assert ep_files
    ep = json.loads(ep_files[0].read_text(encoding="utf-8"))
    assert ep["lifecycle"]["cleanup_status"] in ("success", "skipped", "not_attempted")
    assert ep["lifecycle"]["live_carla_isolation_verified"] is False
    assert ep["persistence"]["status"] in ("success", "in_memory")
    assert ep["initial_scenario"]["route_applied"] is True
    assert "world" in ep["initial_scenario"]
    assert "background_and_traffic_lights" in ep["initial_scenario"]
    step_csv = next(layout.paths["episodes"].glob("*_steps.csv"))
    with step_csv.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert json.loads(row["selected_scores"]) == [2.5]


def test_runner_logs_selection_used_for_decision_not_refreshed_next_observation(monkeypatch):
    class SelectionTraceEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self.selection_seed = 707
            self.candidate_source = "v2x"
            self._last_candidate_meta = {}
            first_pool = [
                {"actor_id": 501, "x": 2.0, "y": 0.0, "valid": True},
                {"actor_id": 502, "x": 3.0, "y": 0.0, "valid": True},
            ]
            next_pool = [{"actor_id": 599, "x": 1.0, "y": 0.0, "valid": True}]
            self._first_selection = NearestSelector().select(first_pool, k=2)
            self._next_selection = NearestSelector().select(next_pool, k=2)
            self._last_selection = {}

        def reset(self, seed=None):
            obs, info = super().reset(seed=seed)
            self._last_selection = {aid: self._first_selection for aid in self.agents}
            self._last_candidate_meta = {
                aid: {"received_count": 2, "received_ids": [501, 502], "received_ages": [0, 0]}
                for aid in self.agents
            }
            return obs, info

        def step(self, actions):
            result = super().step(actions)
            self._last_selection = {aid: self._next_selection for aid in self.agents}
            self._last_candidate_meta = {
                aid: {"received_count": 1, "received_ids": [599], "received_ages": [0]}
                for aid in self.agents
            }
            return result

    env = SelectionTraceEnv()
    _patch_runtime(monkeypatch, lambda *args, **kwargs: env)
    result = run_episode(default_config(), experiment_id="selection_trace", scenario_seed=31,
        episode_index=0, strategy="nearest_k", controller=FakeController())
    decision_rows = result["steps"]
    assert decision_rows
    assert {tuple(row["candidate_ids"]) for row in decision_rows} == {(501, 502)}
    assert {tuple(row["selected_candidate_ids"]) for row in decision_rows} == {(501, 502)}
    assert {row["candidate_pool_size"] for row in decision_rows} == {2}
    assert {row["selected_group_size"] for row in decision_rows} == {2}
    assert {row["selection_seed"] for row in decision_rows} == {707}
    assert {row["grouping_strategy"] for row in decision_rows} == {"nearest_k"}
    assert {row["v2x_received_count"] for row in decision_rows} == {2}
    assert {tuple(row["v2x_received_ids"]) for row in decision_rows} == {(501, 502)}


def test_persistence_failure_invalidates_episode(tmp_path: Path, monkeypatch):
    cfg = default_config()
    _patch_runtime(monkeypatch, lambda *a, **k: FakeEnv())
    layout = ExperimentLayout(tmp_path / "results", "exp_persist")
    import scripts.milestone9.run_paired as rp

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(rp, "atomic_write_csv", boom)
    summary = run_paired_experiment(
        cfg,
        experiment_id="exp_persist",
        results_root=tmp_path / "results",
        pairs=[(7, 0)],
        layout=layout,
    )
    assert summary["pairs_valid_for_analysis"] == 0
    manifest = json.loads((layout.manifest_path).read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"


def test_dry_run_config_still_works_without_carla(tmp_path: Path):
    from scripts.milestone9.run_paired import main

    rc = main(["--dry-run-config"])
    assert rc == 0
