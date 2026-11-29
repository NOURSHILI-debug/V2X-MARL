import numpy as np
import pytest

from marl.carla_adapter import CarlaMARLAdapter


def test_adapter_packs_local_obs_and_centralized_training_state():
    adapter = CarlaMARLAdapter(["cav_0", "cav_1"])
    observations = {"cav_0": np.zeros(56), "cav_1": np.ones(56)}
    masks = {"cav_0": [1, 1, 1, 1, 0, 0], "cav_1": [1, 1, 1, 1, 1, 1]}
    batch = adapter.pack(observations, masks)
    assert batch.observations.shape == (2, 56)
    assert batch.state.shape == (112,)
    np.testing.assert_array_equal(batch.state[:56], batch.observations[0])
    np.testing.assert_array_equal(batch.action_masks[0], masks["cav_0"])
    assert adapter.action_dict([2, 5]) == {"cav_0": 2, "cav_1": 5}


def test_adapter_checks_missing_agents_action_masks_and_reward():
    adapter = CarlaMARLAdapter(["a"])
    with pytest.raises(ValueError, match="missing agents"):
        adapter.pack({}, {})
    with pytest.raises(ValueError, match="valid action"):
        adapter.pack({"a": np.zeros(56)}, {"a": [0] * 6})
    with pytest.raises(ValueError, match="team_reward"):
        adapter.team_reward({})


def test_adapter_episode_boundary_distinguishes_individual_goal_from_shared_done():
    adapter = CarlaMARLAdapter(["a", "b"])
    assert adapter.episode_flags({"a": True, "b": False}, {"a": False, "b": False}) == (False, False)
    assert adapter.episode_flags({"a": True, "b": True}, {"a": False, "b": False}) == (True, False)
    assert adapter.episode_flags({"a": False, "b": False}, {"a": True, "b": True}) == (False, True)
