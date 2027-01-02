"""A small, deterministic stand-in for ``CarlaMultiAgentEnv``.

The selectors, observation builder and action masks are the real ones. Only
driving is simplified, so training, paired runs and the analysis can be tested
from end to end without CARLA. The numbers it produces have no meaning.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import test_milestone9_lifecycle as lifecycle
from envs.obs_builder import build_observation, make_action_mask
from grouping import make_selector

AGENTS = ["cav_0", "cav_1", "cav_2", "cav_3"]


class Waypoint:
    """Shaped like ``carla.Waypoint``: the position is in transform.location."""

    def __init__(self, x, y):
        self.transform = SimpleNamespace(location=lifecycle.FakeLocation(x, y, 0.0))


class FakeStudyEnv:
    """Even scenario seeds time out; odd seeds succeed one step earlier.

    ``cav_3`` always finishes after its second step.
    """

    def __init__(self, *, selection_mode="nearest_k", selection_k=2, learned_selector=None,
                 selection_radius_m=25.0, group_size_control="natural", selection_seed=0,
                 town="Town03", seed=0, horizon=5, fail_reset=None, fail_step=None, **_):
        self.agents = list(AGENTS)
        self.town, self.seed, self.max_steps = town, seed, horizon
        self.selection_k, self.selection_seed = selection_k, selection_seed
        self.candidate_source = "v2x"
        self.group_size_control = group_size_control
        self._selector = make_selector(
            selection_mode, learned_selector=learned_selector,
            radius_m=selection_radius_m, group_size_control=group_size_control)
        self._rng = np.random.default_rng(selection_seed)
        self.world = lifecycle.FakeWorld()
        self.fail_reset, self.fail_step = fail_reset, fail_step
        self.resets: list[dict] = []
        self.closed = 0

    # -- helpers -----------------------------------------------------------
    def _observe(self, *, receive=True):
        observations, self._last_selection, self._last_candidate_meta = {}, {}, {}
        for index, agent in enumerate(self.agents):
            if self.finished[agent]:
                observations[agent] = np.zeros(56, dtype=np.float32)
                continue
            location = self.vehicles[agent].get_transform().location
            ego = {"actor_id": 100 + index, "x": location.x, "y": location.y,
                   "vx": 1.0, "vy": 0.0, "yaw": 0.0}
            pool = []
            for other, name in enumerate(self.agents):
                if receive and name != agent and not self.finished[name]:
                    position = self.vehicles[name].get_transform().location
                    pool.append({"actor_id": 100 + other, "x": position.x, "y": position.y,
                                 "vx": 1.0, "vy": 0.0, "yaw": 0.0})
            selection = self._selector.select(pool, self.selection_k, ego=ego, rng=self._rng)
            self._last_selection[agent] = selection
            self._last_candidate_meta[agent] = {
                "received_count": len(pool), "received_ids": [c["actor_id"] for c in pool],
                "received_ages": [0] * len(pool)}
            observations[agent] = build_observation(
                {**ego, "speed": 1.0 + index, "distance_to_goal": 50.0 - location.x},
                {"next_waypoint_x": location.x + 5.0, "next_waypoint_y": location.y,
                 "speed_limit": 10.0},
                selection.selected_records(), self.action_masks()[agent])
        return observations

    # -- environment interface ---------------------------------------------
    def reset(self, seed=None, town=None, *, selection_seed=None, v2x_seed=None):
        self.seed = self.seed if seed is None else int(seed)
        self.town = town or self.town
        self.resets.append({"seed": self.seed, "town": self.town,
                            "selection_seed": selection_seed, "v2x_seed": v2x_seed})
        if self.fail_reset is not None and self.fail_reset(self):
            raise RuntimeError("simulated CARLA reset failure")
        if selection_seed is not None:
            self.selection_seed = selection_seed
            self._rng = np.random.default_rng(selection_seed)
        self.steps = 0
        self.finished = dict.fromkeys(self.agents, False)
        spacing = 12.0 + self.seed % 5
        self.vehicles, self.goal, self.route = {}, {}, {}
        for index, agent in enumerate(self.agents):
            y = index * spacing
            self.vehicles[agent] = lifecycle.FakeActor(100 + index, "vehicle.tesla.model3", 0.0, y)
            self.goal[agent] = lifecycle.FakeLocation(50.0, y)
            self.route[agent] = [Waypoint(10.0 * point, y) for point in range(6)]
        # As in CARLA, no message can have arrived at reset.
        return self._observe(receive=False), {
            "seed": self.seed, "town": self.town, "spawn_mode": "cluster",
            "spawn_cluster_max_distance": 45.0, "route_applied": True,
            "per_agent": {agent: {"route_applied": True} for agent in self.agents}}

    def action_masks(self):
        return {agent: make_action_mask(index % 2 == 0, index % 2 == 1)
                for index, agent in enumerate(self.agents)}

    def step(self, actions):
        if self.fail_step is not None and self.fail_step(self):
            raise RuntimeError("simulated CARLA step failure")
        self.steps += 1
        for agent, action in actions.items():
            if not self.finished[agent]:
                self.vehicles[agent].get_transform().location.x += 2.0 if action == 1 else 1.0
        if self.steps >= 2:
            self.finished["cav_3"] = True
        success = self.seed % 2 == 1 and self.steps >= self.max_steps - 1
        timeout = not success and self.steps >= self.max_steps
        reached = {agent: success or self.finished[agent] for agent in self.agents}
        reward_terms, kinematics = {}, {}
        for index, agent in enumerate(self.agents):
            action = actions[agent]
            a_long = 0.5 if action == 1 else 0.25
            jerk = 0.1 * (index + 1)
            speed = 1.0 + index
            reward_terms[agent] = {
                "progress": 0.4 if action == 1 else 0.0,
                "collision": 0.0, "safety": 0.0,
                "comfort": -0.05 * (abs(a_long) + abs(jerk)),
                "goal": 0.0, "idle": 0.0,
            }
            kinematics[agent] = {"a_long": a_long, "jerk": jerk, "speed": speed}
        info = {
            "steps": self.steps, "success": success, "collision": False, "off_road": False,
            "stuck": False, "min_ttc": 10.0, "jerk": 0.0,
            "team_reward": sum(sum(terms.values()) for terms in reward_terms.values()) / len(self.agents),
            "v2x": {"episode": {"sent": 12, "delivered": 12, "mean_age": 0.0}},
        }
        if timeout:
            info["final_inactive_agents"] = [a for a in self.agents if self.finished[a]]
            info["final_observation"] = self._observe()
        if success or timeout:
            self.finished = dict.fromkeys(self.agents, True)
        observations = self._observe()
        info["per_agent"] = {
            agent: {"goal_reached": reached[agent], "collision": False, "off_road": False,
                    "stuck": False, "arrival_step": self.steps if reached[agent] else None,
                    "route_progress": 1.0 if reached[agent] else 0.5,
                    "reward_terms": reward_terms[agent], **kinematics[agent]}
            for agent in self.agents}
        return (observations, dict.fromkeys(self.agents, 0.0), reached,
                dict.fromkeys(self.agents, timeout), info)

    def close(self):
        self.closed += 1
        return {"cleanup_status": "success", "isolation_verified": True}
