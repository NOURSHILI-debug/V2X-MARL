"""Episode boundaries, finished agents, and frozen policies for all learners."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from controllers.marl_team import MARLTeamController
from marl.carla_adapter import CarlaMARLAdapter
from marl.checkpoints import greedy_actions, load_learner_checkpoint
from marl.mappo import MAPPO, RolloutBuffer, compute_gae
from marl.qmix import QMIX
from marl.vdn import VDN

AGENTS = ["cav_0", "cav_1", "cav_2", "cav_3"]
ALGORITHMS = ("vdn", "qmix", "mappo")


def _learner(algorithm, n_agents=4, obs_dim=56, seed=0):
    torch.manual_seed(seed)
    if algorithm == "vdn":
        return VDN(n_agents, obs_dim, 6, hidden=8, seed=seed)
    cls = QMIX if algorithm == "qmix" else MAPPO
    return cls(n_agents, obs_dim, n_agents * obs_dim, 6, hidden_dim=8, seed=seed)


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    observations = {a: rng.normal(size=56).astype(np.float32) for a in AGENTS}
    masks = {a: np.ones(6, dtype=bool) for a in AGENTS}
    return observations, masks


# ---- adapter ---------------------------------------------------------------
def test_finished_agents_may_only_keep_and_environment_masks_are_not_modified():
    observations, masks = _inputs()
    batch = CarlaMARLAdapter(AGENTS).pack(observations, masks, inactive_agents=("cav_2",))
    assert batch.action_masks[2].tolist() == [True] + [False] * 5
    assert batch.action_masks[[0, 1, 3]].all()
    assert masks["cav_2"].all()
    with pytest.raises(ValueError, match="unknown inactive agents"):
        CarlaMARLAdapter(AGENTS).pack(observations, masks, inactive_agents=("cav_9",))


def test_truncation_without_the_final_observation_is_an_error_not_a_zero_state():
    observations, masks = _inputs()
    adapter = CarlaMARLAdapter(AGENTS)
    batch = adapter.pack(observations, masks)
    assert adapter.transition_target(batch, {}, masks, truncated=False) is batch
    with pytest.raises(ValueError, match="final_observation"):
        adapter.transition_target(batch, {}, masks, truncated=True)


# ---- MAPPO -----------------------------------------------------------------
def _rollout(rewards, dones):
    rng = np.random.default_rng(0)
    buffer = RolloutBuffer(16, 2, 3, 6, 2)
    for reward, done in zip(rewards, dones):
        buffer.add(rng.normal(size=(2, 3)), rng.normal(size=6), np.array([0, 1]),
                   np.log([0.5, 0.5]), 0.0, reward, np.ones((2, 2), bool), done, False,
                   rng.normal(size=6))
    return buffer


def test_mappo_reward_scale_changes_the_critic_targets():
    def critic_after_update(scale):
        torch.manual_seed(0)
        learner = MAPPO(2, 3, 6, 2, hidden_dim=8, reward_scale=scale, seed=0, ppo_epochs=1)
        learner.update(_rollout([5.0 * i for i in range(8)], [False] * 7 + [True]))
        return torch.cat([p.detach().flatten() for p in learner.critic.parameters()])

    assert not torch.equal(critic_after_update(1.0), critic_after_update(0.01))
    assert torch.equal(critic_after_update(1.0), critic_after_update(1.0))


def test_interrupted_episode_does_not_leak_advantage_from_the_next_one():
    buffer = _rollout([0.0, 100.0], [False, True])
    leaked, _ = buffer.compute_gae(0.99, 0.95, np.zeros(2))
    assert leaked[0] == pytest.approx(0.99 * 0.95 * 100.0)

    buffer = _rollout([0.0], [False])
    buffer.mark_boundary()
    assert buffer.truncated[0] and not buffer.terminated[0]
    buffer.add(*_transition(100.0))
    fixed, _ = buffer.compute_gae(0.99, 0.95, np.array([2.0, 0.0]))
    assert fixed[0] == pytest.approx(0.99 * 2.0)  # still bootstraps from its next state


def _transition(reward):
    return (np.zeros((2, 3)), np.zeros(6), np.array([0, 0]), np.zeros(2), 0.0, reward,
            np.ones((2, 2), bool), True, False, np.zeros(6))


def test_mark_boundary_does_not_relabel_a_real_termination():
    buffer = _rollout([1.0], [True])
    buffer.mark_boundary()
    assert buffer.terminated[0] and not buffer.truncated[0]
    empty = RolloutBuffer(2, 2, 3, 6, 2)
    empty.mark_boundary()
    assert len(empty) == 0


def test_gae_bootstraps_after_truncation_but_not_after_termination():
    args = (np.array([1.0]), np.array([0.5]), np.array([10.0]))
    terminated, _ = compute_gae(*args, np.array([True]), np.array([False]), 0.9, 0.95)
    truncated, _ = compute_gae(*args, np.array([False]), np.array([True]), 0.9, 0.95)
    assert terminated[0] == pytest.approx(1.0 - 0.5)
    assert truncated[0] == pytest.approx(1.0 + 0.9 * 10.0 - 0.5)


def test_finished_agents_add_nothing_to_the_mappo_policy_loss():
    learner = _learner("mappo")
    observations, masks = _inputs()
    observations["cav_3"] = np.zeros(56, dtype=np.float32)
    batch = CarlaMARLAdapter(AGENTS).pack(observations, masks, inactive_agents=("cav_3",))
    actions, log_probs, _ = learner.act_with_info(batch.observations, batch.action_masks, batch.state)
    assert actions[3] == 0
    assert log_probs[3] == pytest.approx(0.0, abs=1e-6)
    new_log_probs, entropy = learner.evaluate_actions(
        torch.as_tensor(batch.observations[None]), torch.as_tensor(batch.action_masks[None]),
        torch.as_tensor(actions[None]))
    (new_log_probs[0, 3] + entropy[0, 3]).backward()
    gradient = sum(float(p.grad.abs().sum()) for p in learner.actor.parameters() if p.grad is not None)
    assert gradient == pytest.approx(0.0, abs=1e-5)


# ---- value decomposition ---------------------------------------------------
@torch.no_grad()
def test_vdn_and_qmix_bootstrap_only_when_the_episode_did_not_terminate():
    rng = np.random.default_rng(0)
    obs = torch.as_tensor(rng.normal(size=(2, 4, 56)), dtype=torch.float32)
    state = obs.reshape(2, -1)
    actions = torch.zeros((2, 4), dtype=torch.int64)
    reward = torch.tensor([1.0, 1.0])
    terminated = torch.tensor([0.0, 1.0])
    masks = torch.ones((2, 4, 6))

    vdn = _learner("vdn")
    targets = vdn.td_target((obs, actions, reward, obs, terminated, masks))
    expected = vdn.target(obs)[0].max(dim=-1).values.sum()
    assert targets[0] == pytest.approx(float(1.0 + vdn.gamma * expected), rel=1e-5)
    assert targets[1] == pytest.approx(1.0)
    chosen = vdn.q(obs)[:, :, 0]
    assert torch.allclose(vdn.q_tot(obs, actions), chosen.sum(dim=1))

    qmix = _learner("qmix")
    targets = qmix.td_target((obs, state, actions, reward, obs, state, terminated, masks))
    best = qmix.target_agent_q(obs).max(dim=-1).values
    expected = qmix.target_mixer(best, state)[0]
    assert targets[0] == pytest.approx(float(1.0 + qmix.gamma * expected), rel=1e-5)
    assert targets[1] == pytest.approx(1.0)


def test_qmix_mixer_is_monotonic_and_depends_on_the_state():
    qmix = _learner("qmix")
    values = torch.randn(32, 4, requires_grad=True)
    states = torch.randn(32, 224)
    qmix.mixer(values, states).sum().backward()
    assert (values.grad >= 0.0).all()
    same_values = values.detach()
    assert not torch.allclose(qmix.mixer(same_values, states),
                              qmix.mixer(same_values, torch.randn(32, 224)))


# ---- checkpoints and frozen policy -----------------------------------------
def _controller(algorithm, path, **changes):
    settings = dict(
        algorithm=algorithm, checkpoint_path=str(path), training_seed=7,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    settings.update(changes)
    return MARLTeamController(**settings)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_loading_a_checkpoint_reproduces_actions_and_keeps_the_global_rng(algorithm, tmp_path):
    learner = _learner(algorithm)
    path = tmp_path / "policy.pt"
    learner.save(path)
    torch.manual_seed(123)
    expected_draw = torch.rand(3)
    torch.manual_seed(123)
    loaded = load_learner_checkpoint(algorithm, path)
    assert torch.equal(torch.rand(3), expected_draw)
    observations, masks = _inputs()
    batch = CarlaMARLAdapter(AGENTS).pack(observations, masks)
    np.testing.assert_array_equal(
        greedy_actions(algorithm, learner, batch.observations, batch.action_masks),
        greedy_actions(algorithm, loaded, batch.observations, batch.action_masks))


def test_unknown_algorithms_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unsupported algorithm"):
        load_learner_checkpoint("dqn", tmp_path / "x.pt")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_frozen_policy_is_deterministic_masked_and_decentralized(algorithm, tmp_path):
    path = tmp_path / "policy.pt"
    _learner(algorithm).save(path)
    controller = _controller(algorithm, path)
    rng = np.random.default_rng(5)
    for trial in range(20):
        observations, _ = _inputs(seed=trial)
        masks = {a: rng.random(6) < 0.5 for a in AGENTS}
        for mask in masks.values():
            mask[3] = True  # the environment always allows emergency braking
        actions = controller.act_team(AGENTS, observations, masks)
        assert list(actions) == AGENTS
        assert actions == controller.act_team(AGENTS, observations, masks)
        assert all(masks[a][actions[a]] for a in AGENTS)
        # One agent's action must not depend on what the others observe.
        changed = {**observations, "cav_1": observations["cav_1"] + 3.0}
        again = controller.act_team(AGENTS, changed, masks)
        assert all(again[a] == actions[a] for a in AGENTS if a != "cav_1")
    finished = controller.act_team(AGENTS, observations, masks, inactive_agents=("cav_0",))
    assert finished["cav_0"] == 0


def test_frozen_policy_rejects_wrong_files_and_wrong_contracts(tmp_path):
    path = tmp_path / "policy.pt"
    _learner("vdn").save(path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _controller("vdn", path, checkpoint_sha256="0" * 64)
    with pytest.raises(FileNotFoundError, match="not stored in git"):
        _controller("vdn", path, checkpoint_path=str(tmp_path / "missing.pt"))
    with pytest.raises(ValueError, match="not a QMIX checkpoint"):
        _controller("qmix", path)
    with pytest.raises(ValueError, match="expected 4 agents"):
        observations, masks = _inputs()
        _controller("vdn", path).act_team(AGENTS[:2], observations, masks)
    other = tmp_path / "small.pt"
    _learner("vdn", n_agents=2).save(other)
    with pytest.raises(ValueError, match="n_agents=2"):
        _controller("vdn", other)
