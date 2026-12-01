"""Run the real CARLA environment's reset() and step() on an in-memory simulator.

Only the CARLA API is faked. The environment, V2X channel, selectors,
observation builder and learner adapter are the real ones.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import test_carla_reward_state as fakes
from carla_stub import import_carla_env
from envs.obs_builder import CAND, EGO, ROUTE
from envs.v2x_channel import V2XConfig
from marl.carla_adapter import CarlaMARLAdapter, inactive_agents

N_AGENTS = 4


class _World(fakes.FakeWorld):
    def __init__(self):
        super().__init__()
        # Four vehicles 10 m apart, all within V2X range of each other.
        self.spawn_points = [
            fakes.FakeTransform(fakes.FakeLocation(0.0, 10.0 * index)) for index in range(N_AGENTS)
        ]


class _Client(fakes.FakeClient):
    def __init__(self, _host, _port):
        self.world = _World()

    def apply_batch_sync(self, commands, _do_tick):
        """Really remove the actors, so a second reset passes its cleanup checks."""
        remaining = [actor for actor in self.world.actors if actor.id not in commands]
        self.world.actors = fakes.FakeActors(remaining)
        return [SimpleNamespace(actor_id=actor_id, error="") for actor_id in commands]


class _Lease:
    port = 18000
    tm = fakes.FakeTrafficManager()

    def set_synchronous_mode(self, *_args, **_kwargs):
        return {}

    def verify_exclusive(self):
        return {"verified": True}

    def dispose(self):
        return {"status": "success"}


@pytest.fixture
def make_env(monkeypatch):
    module = import_carla_env()
    api = SimpleNamespace(
        Client=_Client, Location=fakes.FakeLocation, Transform=fakes.FakeTransform,
        LaneType=SimpleNamespace(Driving=1),
        TrafficLightState=SimpleNamespace(Red=1, Yellow=2),
        VehicleControl=lambda **kwargs: SimpleNamespace(**kwargs),
        command=SimpleNamespace(DestroyActor=lambda actor_id: actor_id),
    )
    monkeypatch.setattr(module, "carla", api)
    monkeypatch.setattr(
        module.TrafficManagerLease, "acquire", classmethod(lambda cls, *a, **k: _Lease()))
    # Sensors need a live server; nobody collides in this fake world.
    monkeypatch.setattr(module, "CollisionMonitor", lambda *a, **k: SimpleNamespace(
        is_collided=lambda _agent: False,
        destroy=lambda: {"sensor_actor_ids": [], "destroy_results": [], "errors": []}))

    def factory(**kwargs):
        settings = dict(
            town="Town03", n_agents=N_AGENTS, reset_traffic_lights=False, max_steps=3,
            candidate_source="v2x", selection_mode="nearest_k", selection_k=2,
            selection_seed=1, v2x_seed=1,
        )
        settings.update(kwargs)
        return module.CarlaMultiAgentEnv(**settings)

    return factory


def _keep(env):
    return {agent: 0 for agent in env.agents}


def test_reset_and_step_keep_the_agent_observation_and_state_contracts(make_env):
    env = make_env()
    observations, info = env.reset(seed=3)
    assert list(observations) == env.agents == ["cav_0", "cav_1", "cav_2", "cav_3"]
    assert info["per_agent"]["cav_0"]["selection"]["pool_size"] == 0  # no message at reset
    adapter = CarlaMARLAdapter(env.agents)
    for _ in range(2):
        batch = adapter.pack(observations, env.action_masks())
        assert batch.observations.shape == (4, 56)
        assert batch.state.shape == (224,)
        assert batch.action_masks.shape == (4, 6)
        for index, agent in enumerate(env.agents):
            np.testing.assert_array_equal(batch.state[56 * index:56 * (index + 1)], observations[agent])
        observations, rewards, terminated, truncated, info = env.step(_keep(env))
        assert list(observations) == list(rewards) == env.agents
        assert list(terminated) == list(truncated) == env.agents


def test_selected_teammates_come_from_received_messages_and_fill_the_observation(make_env):
    env = make_env()
    env.reset(seed=3)
    observations, *_, info = env.step(_keep(env))
    for agent in env.agents:
        selection = info["per_agent"][agent]["selection"]
        received = info["per_agent"][agent]["v2x_received"]["sender_ids"]
        own_id = env.vehicles[agent].id
        assert own_id not in received
        assert set(selection["candidate_ids"]) <= set(received)
        assert selection["selected_count"] == 2
        slots = observations[agent][EGO + ROUTE:EGO + ROUTE + CAND].reshape(6, 6)
        assert int(slots[:, 5].sum()) == 2


def test_message_delay_hides_teammates_until_messages_arrive(make_env):
    env = make_env(v2x_config=V2XConfig(range_m=50.0, delay_steps=1))
    env.reset(seed=3)
    *_, first = env.step(_keep(env))
    *_, second = env.step(_keep(env))
    assert first["per_agent"]["cav_0"]["selection"]["pool_size"] == 0
    assert second["per_agent"]["cav_0"]["selection"]["pool_size"] == 3
    assert set(second["per_agent"]["cav_0"]["v2x_received"]["ages"]) == {1}


def test_total_packet_loss_leaves_no_teammates(make_env):
    env = make_env(v2x_config=V2XConfig(range_m=50.0, loss_prob=1.0))
    env.reset(seed=3)
    *_, info = env.step(_keep(env))
    assert all(info["per_agent"][a]["selection"]["selected_count"] == 0 for a in env.agents)
    assert info["v2x"]["dropped_by_loss"] == 12  # 4 senders x 3 receivers


def test_timeout_reports_the_real_last_observation_for_bootstrapping(make_env):
    env = make_env(max_steps=2)
    env.reset(seed=3)
    *_, info = env.step(_keep(env))
    assert "final_observation" not in info  # only present when an episode times out
    observations, _, terminated, truncated, info = env.step(_keep(env))
    assert all(truncated.values()) and not any(terminated.values())
    # The returned observation contract is unchanged: finished agents are zero.
    assert all(not value.any() for value in observations.values())
    assert info["final_inactive_agents"] == []
    for agent in env.agents:
        final = info["final_observation"][agent]
        assert final.shape == (56,) and final.any()
        assert int(final[EGO + ROUTE:EGO + ROUTE + CAND].reshape(6, 6)[:, 5].sum()) == 2
    # The channel still advances exactly once per decision step.
    assert info["v2x"]["step_index"] == env.step_count == 2
    assert env._last_selection == {}

    adapter = CarlaMARLAdapter(env.agents)
    masks = env.action_masks()
    following = adapter.pack(observations, masks, inactive_agents=inactive_agents(env))
    target = adapter.transition_target(following, info, masks, truncated=True)
    assert target.state.any() and not following.state.any()
    assert target.action_masks[:, 1].all()  # still active, so more than KEEP is allowed


def test_agents_that_finished_before_the_timeout_stay_inactive_in_the_target(make_env):
    env = make_env(max_steps=1)
    env.reset(seed=3)
    env.reached["cav_1"] = env.finished["cav_1"] = True
    *_, info = env.step(_keep(env))
    assert info["final_inactive_agents"] == ["cav_1"]
    assert not info["final_observation"]["cav_1"].any()
    adapter = CarlaMARLAdapter(env.agents)
    target = adapter.pack(info["final_observation"], env.action_masks(),
                          inactive_agents=info["final_inactive_agents"])
    assert target.action_masks[1].tolist() == [True] + [False] * 5


def test_route_progress_is_a_distance_fraction_and_one_at_the_goal(make_env):
    env = make_env()
    env.reset(seed=3)
    env.vehicles["cav_0"].transform.location.x += 30.0
    *_, info = env.step(_keep(env))
    progress = {a: info["per_agent"][a]["route_progress"] for a in env.agents}
    assert 0.0 < progress["cav_0"] < 1.0
    assert progress["cav_1"] == 0.0
    assert not info["per_agent"]["cav_0"]["goal_reached"]
    env.reached["cav_1"] = True
    assert env._route_progress("cav_1") == 1.0


def _random_choices(env, seed, **seeds):
    _, info = env.reset(seed=seed, **seeds)
    choices = []
    for _ in range(2):
        *_, step = env.step(_keep(env))
        choices.append([tuple(step["per_agent"][a]["selection"]["selected_ids"]) for a in env.agents])
    # Actor IDs grow on every reset, so compare them with the ego's own ID.
    first_id = min(vehicle.id for vehicle in env.vehicles.values())
    relative = [[tuple(i - first_id for i in ids) for ids in step] for step in choices]
    return relative, info


def test_explicit_episode_seeds_make_random_selection_independent_of_history(make_env):
    env = make_env(selection_mode="random_k")
    first, info = _random_choices(env, 3, selection_seed=77, v2x_seed=88)
    assert (info["selection_seed"], info["v2x_seed"]) == (77, 88)
    _random_choices(env, 4, selection_seed=5, v2x_seed=6)  # a different episode in between
    again, _ = _random_choices(env, 3, selection_seed=77, v2x_seed=88)
    assert first == again


def test_explicit_v2x_seed_restarts_the_channel_stream(make_env):
    env = make_env(v2x_config=V2XConfig(range_m=50.0, loss_prob=0.5))

    def dropped(v2x_seed):
        env.reset(seed=3, v2x_seed=v2x_seed)
        return [env.step(_keep(env))[4]["per_agent"]["cav_0"]["v2x_received"]["count"]
                for _ in range(2)]

    reference = dropped(11)
    assert dropped(11) == reference
    assert any(dropped(seed) != reference for seed in range(12, 20))


def test_group_size_control_is_applied_and_recorded_by_the_environment(make_env):
    env = make_env(selection_mode="random_k", group_size_control="matched_fixed_radius")
    _, reset_info = env.reset(seed=3)
    assert reset_info["group_size_control"] == "matched_fixed_radius"
    # Spawn points are shuffled, so place the vehicles explicitly. Only cav_1
    # is within 25 m of cav_0, but all three are within V2X range.
    for agent, y in zip(env.agents, (0.0, 10.0, 30.0, 40.0)):
        location = env.vehicles[agent].transform.location
        location.x, location.y = 0.0, y
    *_, info = env.step(_keep(env))
    selection = info["per_agent"]["cav_0"]["selection"]
    assert selection["group_size_control"] == "matched_fixed_radius"
    assert selection["candidate_count"] == 3
    assert selection["size_cap"] == selection["selected_group_size"] == 1
    assert selection["missing_slots"] == 1


def test_environment_rejects_unknown_group_size_control(make_env):
    with pytest.raises(ValueError, match="group_size_control"):
        make_env(group_size_control="always_two")
