"""CARLA-free regression tests for owned-actor cleanup and isolation checks."""
from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import pytest


class DestroyActor:
    def __init__(self, actor_id):
        self.actor_id = actor_id


@pytest.fixture(autouse=True)
def isolate_env_import():
    previous = sys.modules.pop("envs.carla_env", None)
    yield
    sys.modules.pop("envs.carla_env", None)
    if previous is not None:
        sys.modules["envs.carla_env"] = previous


def env_module(monkeypatch):
    fake_carla = SimpleNamespace(command=SimpleNamespace(DestroyActor=DestroyActor))
    monkeypatch.setitem(sys.modules, "carla", fake_carla)
    sys.modules.pop("envs.carla_env", None)
    module = importlib.import_module("envs.carla_env")
    monkeypatch.setattr(module, "carla", fake_carla)
    return module


class Actor:
    def __init__(self, actor_id, type_id="vehicle.test"):
        self.id, self.type_id = actor_id, type_id


class World:
    def __init__(self, actors=(), settings=None, *, query_error=None, tick_error=None):
        self.actors = {actor.id: actor for actor in actors}
        self.settings = settings or SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
        self.query_error, self.tick_error = query_error, tick_error

    def get_actors(self, actor_ids=None):
        if self.query_error:
            raise self.query_error
        if actor_ids is None:
            return list(self.actors.values())
        return [self.actors[i] for i in actor_ids if i in self.actors]

    def get_settings(self):
        return SimpleNamespace(**vars(self.settings))

    def apply_settings(self, settings):
        self.settings = settings

    def tick(self):
        if self.tick_error:
            raise self.tick_error


class Client:
    def __init__(self, world, *, response_error=None, batch_error=None, remove=True):
        self.world, self.response_error, self.batch_error, self.remove = world, response_error, batch_error, remove
        self.commands = []

    def apply_batch_sync(self, commands, do_tick=False):
        if self.batch_error:
            raise self.batch_error
        self.commands.extend(commands)
        if self.remove:
            for command in commands:
                self.world.actors.pop(command.actor_id, None)
        return [SimpleNamespace(actor_id=command.actor_id, error=self.response_error or "",
                                has_error=lambda error=self.response_error: bool(error))
                for command in commands]


def make_env(monkeypatch, *, actor_present=True, **client_kwargs):
    module = env_module(monkeypatch)
    actor = Actor(7)
    world = World([actor] if actor_present else [])
    env = module.CarlaMultiAgentEnv.__new__(module.CarlaMultiAgentEnv)
    env.world = world
    env.client = Client(world, **client_kwargs)
    env._owned_actors = {7: actor} if actor_present else {7: actor}
    env._owned_actor_kinds = {7: "controlled_vehicle"}
    env.monitor = None
    env.vehicles, env.target_speed, env.route, env.goal = {}, {}, {}, {}
    env.reached, env.stuck_steps, env.off_road_steps, env.route_applied = {}, {}, {}, {}
    env.finished, env.stop_reason = {}, {}
    env.cleanup_diagnostics = {}
    return env


def test_destroy_batch_success_and_absence_verification(monkeypatch):
    env = make_env(monkeypatch)
    report = env._destroy_actors()
    assert report["status"] == "success"
    assert report["batch_responses"] == [{"actor_id": 7, "response_actor_id": 7,
                                          "status": "accepted", "error": None}]
    assert report["actor_absence_verified"] is True
    assert report["post_cleanup_actor_ids_present"] == []


def test_already_gone_actor_is_recorded_and_not_destroyed_again(monkeypatch):
    env = make_env(monkeypatch, actor_present=False)
    report = env._destroy_actors()
    assert report["status"] == "success"
    assert report["already_absent_actor_ids"] == [7]
    assert env.client.commands == []


@pytest.mark.parametrize("kwargs", [
    {"remove": False},
    {"response_error": "destroy rejected", "remove": False},
    {"batch_error": TimeoutError("RPC timeout")},
    {"batch_error": ConnectionError("RPC disconnected")},
])
def test_cleanup_fails_if_actor_remains_or_rpc_fails(monkeypatch, kwargs):
    env = make_env(monkeypatch, **kwargs)
    report = env._destroy_actors()
    assert report["status"] == "failed"
    assert report["actor_absence_verified"] is False
    assert report["post_cleanup_actor_ids_present"] == [7]
    assert report["errors"]


def test_world_query_or_tick_timeout_is_reported(monkeypatch):
    env = make_env(monkeypatch)
    env.world.tick_error = TimeoutError("tick timeout")
    report = env._destroy_actors()
    assert "world tick after destroy: TimeoutError: tick timeout" in report["errors"]
    assert report["actor_absence_verified"] is True
    assert report["status"] == "failed"


def test_monitor_sensors_are_owned_destroyed_and_verified(monkeypatch):
    env = make_env(monkeypatch, actor_present=False)
    sensor = Actor(9, "sensor.other.collision")
    env.world.actors[9] = sensor

    class Monitor:
        def destroy(self):
            env.world.actors.pop(9, None)
            return {"sensor_actor_ids": [9], "errors": [], "destroy_results": [{"result": True}]}

    env.monitor = Monitor()
    report = env._destroy_actors()
    assert report["monitor"]["status"] == "success"
    assert report["monitor"]["verified_absent"] is True
    assert report["actor_absence_verified"] is True


def test_monitor_destroyed_sensor_is_not_submitted_a_second_time(monkeypatch):
    env = make_env(monkeypatch)
    sensor = Actor(9, "sensor.other.collision")
    env.world.actors[9] = sensor

    class TickClearsPendingSensorWorld(World):
        def tick(self):
            self.actors.pop(9, None)

    env.world = TickClearsPendingSensorWorld([env._owned_actors[7], sensor])
    env.client = Client(env.world)

    class Monitor:
        def destroy(self):
            # CARLA may continue to show the actor in its current inventory
            # until a tick, despite Actor.destroy() already accepting it.
            return {
                "sensor_actor_ids": [9],
                "errors": [],
                "destroy_results": [{"actor_id": 9, "result": True}],
            }

    env.monitor = Monitor()
    report = env._destroy_actors()
    submitted = [command.actor_id for command in env.client.commands]
    assert submitted == [7]
    assert report["status"] == "success"
    assert report["actor_absence_verified"] is True
    assert report["monitor"]["verified_absent"] is True


def test_exact_world_settings_restore_and_mismatch_detection(monkeypatch):
    env = make_env(monkeypatch)
    env._original_world_settings = {"synchronous_mode": True, "fixed_delta_seconds": 0.05}
    env.world.settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
    report = env._restore_world_settings()
    assert report["verified"] is True
    assert report["after"] == env._original_world_settings

    env.world.settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
    env.world.apply_settings = lambda settings: None
    report = env._restore_world_settings()
    assert report["verified"] is False


def test_unknown_traffic_manager_state_keeps_isolation_false(monkeypatch):
    env = make_env(monkeypatch, actor_present=False)
    env._original_world_settings = {"synchronous_mode": False, "fixed_delta_seconds": None}
    env.tm_port = 18000
    env.tm = SimpleNamespace(set_synchronous_mode=lambda value: pytest.fail("must not change an unowned TM"))
    report = env._stop_sync_and_destroy(dispose_tm=True)
    assert report["traffic_manager"]["status"] == "failed"
    assert report["cleanup_status"] == "unverified"
    assert report["isolation_verified"] is False


def test_verified_owned_traffic_manager_disposal_can_verify_isolation(monkeypatch):
    env = make_env(monkeypatch, actor_present=False)
    env._original_world_settings = {"synchronous_mode": False, "fixed_delta_seconds": None}
    env.tm_port = 18000

    class Lease:
        port = 18000

        def dispose(self):
            return {"status": "success", "listener_absence_verified": True,
                    "state_readback_available": False}

    env.tm_lease = Lease()
    report = env._stop_sync_and_destroy(dispose_tm=True)
    assert report["traffic_manager"]["verified"] is True
    assert report["traffic_manager"]["listener_absence_verified"] is True
    assert report["cleanup_status"] == "success"
    assert report["isolation_verified"] is True


def test_actor_cleanup_failure_cannot_be_hidden_by_successful_tm_and_world_restore(monkeypatch):
    env = make_env(monkeypatch, remove=False)
    env._original_world_settings = {"synchronous_mode": False, "fixed_delta_seconds": None}
    env.tm_port = 18000

    class Lease:
        port = 18000
        def dispose(self):
            return {"status": "success", "listener_absence_verified": True,
                    "state_readback_available": False}

    env.tm_lease = Lease()
    report = env._stop_sync_and_destroy(dispose_tm=True)
    assert report["actor_cleanup"]["status"] == "failed"
    assert report["traffic_manager"]["verified"] is True
    assert report["cleanup_status"] == "unverified"
    assert report["isolation_verified"] is False

