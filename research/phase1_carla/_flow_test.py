"""Offline flow test for run_baseline/run_density using a fake CARLA environment.

Exercises the per-episode record keeping, collision classification, cleanup
reporting and repro comparison without a running simulator.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common, run_baseline, run_density


class Vec:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0

    def length(self):
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)


class Transform:
    def __init__(self, x, y, yaw=0.0):
        self.location = Vec(x, y, 0.0)
        self.rotation = Vec(0.0, 0.0, yaw)


class FakeVehicle:
    def __init__(self, actor_id, x, y):
        self.id = actor_id
        self._t = Transform(x, y)
        self._v = Vec(0.5, 0.0, 0.0)

    def get_transform(self):
        return self._t

    def get_velocity(self):
        return self._v

    def get_location(self):
        return self._t.location


class FakeMonitor:
    def __init__(self):
        self.collision_events = {f"cav_{i}": [] for i in range(4)}


class FakeActor:
    def __init__(self, transform):
        self._t = transform

    def get_transform(self):
        return self._t

    def get_velocity(self):
        return Vec(1.0, 0.0, 0.0)


class FakeWorld:
    def __init__(self):
        self._actors = {}

    def get_actor(self, actor_id):
        return self._actors.get(int(actor_id))


class FakeEnv:
    """Minimal slice of CarlaMultiAgentEnv used by the run scripts."""

    def __init__(self):
        self.agents = [f"cav_{i}" for i in range(4)]
        self.vehicles = {a: FakeVehicle(100 + i, 1.0 * i, 0.0) for i, a in enumerate(self.agents)}
        self.monitor = FakeMonitor()
        self.world = FakeWorld()
        self._step = 0
        self._done = False

    def reset(self, seed=None, town=None, *, selection_seed=None, v2x_seed=None):
        self._step = 0
        self._done = False
        self.vehicles = {a: FakeVehicle(100 + i, 1.0 * i, 0.0) for i, a in enumerate(self.agents)}
        self.monitor = FakeMonitor()
        obs = {a: [0.0] * 56 for a in self.agents}
        info = {"selection_seed": selection_seed, "v2x_seed": v2x_seed, "route_applied": True}
        return obs, info

    def action_masks(self):
        return {a: [True] * 6 for a in self.agents}

    def step(self, actions):
        self._step += 1
        for i, a in enumerate(self.agents):
            self.vehicles[a]._t = Transform(1.0 * i + 0.2 * self._step, 0.0)
        if self._step == 12:
            self.monitor.collision_events["cav_1"].append(
                {"other_actor_id": 900, "frame": self._step}
            )
        info = {
            "per_agent": {
                a: {
                    "collision": False,
                    "stop_reason": None,
                    "selection": {
                        "candidate_ids": [101, 102, 900] if i == 0 else [101],
                        "pool_size": 3 if i == 0 else 1,
                        "selected_count": 2 if i == 0 else 1,
                        "selected_ids": [101, 102] if i == 0 else [101, None],
                        "size_cap": 2,
                    },
                }
                for i, a in enumerate(self.agents)
            },
            "ending_reason": "timeout" if self._step >= 20 else None,
            "goal_reached": False,
            "collision": False,
        }
        self._done = self._step >= 20
        obs = {a: [0.0] * 56 for a in self.agents}
        rewards = {a: 0.0 for a in self.agents}
        return obs, rewards, {a: self._done for a in self.agents}, {a: False for a in self.agents}, info

    def close(self):
        return {"cleanup_status": "success", "errors": []}


class FakeTraffic:
    """Stand-in for common.BackgroundTraffic with the same surface."""

    def __init__(self, env, seed, density):
        self.env = env
        self.density = density
        self.vehicle_ids = set()
        self._actors = []

    def spawn(self):
        for i in range(self.density):
            actor = FakeActor(Transform(20.0 + i, 5.0))
            self.env.world._actors[900 + i] = actor
            self._actors.append(900 + i)
            self.vehicle_ids.add(900 + i)
        return {
            "requested": self.density,
            "spawned": self.density,
            "spawn_failures": 0,
            "spawn_failure_details": [],
            "initial_transforms": [
                {"order": i, "actor_id": 900 + i, "blueprint": common.BACKGROUND_BLUEPRINT,
                 "x": 20.0 + i, "y": 5.0, "z": 0.0, "yaw": 0.0}
                for i in range(self.density)
            ],
        }

    def events(self):
        return [{"background_actor_id": 900, "other_actor_id": 101, "frame": 7}] if self.density else []

    def close(self):
        for actor_id in list(self._actors):
            self.env.world._actors.pop(actor_id, None)
        self.vehicle_ids.clear()
        return {"destroyed_vehicles": len(self._actors), "remaining_actor_ids": [],
                "cleanup_ok": True, "errors": []}


def main() -> int:
    env = FakeEnv()

    episode, trace = run_baseline.run_episode(env, 9101, steps=20)
    assert episode["steps"] == 20, episode["steps"]
    assert episode["pool"]["pool_3_plus"] == 20, episode["pool"]
    assert episode["controller_timing"]["n"] == 80, episode["controller_timing"]["n"]
    assert len(trace) == 80, len(trace)
    print("baseline flow ok:", episode["decisions_per_second"] is not None,
          episode["ending_reason"], episode["reset_v2x_seed"])

    common.BackgroundTraffic = FakeTraffic
    first = run_density.run_episode(env, 9101, 5, 20, trace_background=True)
    second = run_density.run_episode(env, 9101, 5, 20, trace_background=True)
    ep, decisions, positions = first
    assert ep["spawn"]["spawned"] == 5, ep["spawn"]
    assert ep["background_collisions"]["cav"] == 1, ep["background_collisions"]
    assert ep["cav_collisions"]["background"] == 1, ep["cav_collisions"]
    assert ep["traffic_cleanup"]["cleanup_ok"] is True
    assert len(positions) == 20 * 9, len(positions)  # 4 CAVs + 5 background each step
    assert ep["pool"]["with_background_candidate_pct"] > 0
    comparison = run_density._compare_runs(
        {"episode": first[0], "decisions": first[1], "positions": first[2]},
        {"episode": second[0], "decisions": second[1], "positions": second[2]},
    )
    assert comparison["initial_cav_max_delta_m"] == 0.0
    assert comparison["trajectory_identical"] is True, comparison["trajectory"]
    assert comparison["initial_background_max_delta_m"] == 0.0
    print("density flow ok:", ep["pool"]["pool_3_plus_pct"], comparison["first_divergence_step_gt_5cm"])

    zero = run_density.run_episode(env, 9101, 0, 20, trace_background=False)
    assert zero[0]["spawn"]["spawned"] == 0
    assert zero[0]["background_collisions"]["background"] == 0
    print("density-0 flow ok:", zero[0]["pool"]["pool_3_plus_pct"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
