"""Scientific validity of teammate selection: size control and learned features."""

from __future__ import annotations

import math

import numpy as np
import pytest

from grouping import (
    MATCHED_FIXED_RADIUS,
    FixedRadiusSelector,
    LearnedSelector,
    NearestSelector,
    make_selector,
)
from grouping.learned_sel import FEATURE_NAMES

EGO = {"actor_id": 999, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "yaw": 0.0}
STRATEGIES = ("learned_k", "fixed_radius_k", "random_k", "nearest_k")


def _pool(rng, size):
    return [
        {"actor_id": index, "x": float(x), "y": float(y)}
        for index, (x, y) in enumerate(rng.uniform(-35.0, 35.0, size=(size, 2)))
    ]


def _selector(strategy, control):
    learned = None
    if strategy == "learned_k":
        # Prefers the farthest candidates, so it disagrees with fixed-radius.
        learned = LearnedSelector.from_weights([0, 0, 1, 0, 0, 0, 0])
    return make_selector(strategy, learned_selector=learned, group_size_control=control)


def test_matched_control_equalizes_size_without_inventing_teammates():
    rng = np.random.default_rng(0)
    seen_caps = set()
    for _ in range(200):
        pool = _pool(rng, int(rng.integers(0, 6)))
        reference = FixedRadiusSelector(25.0).select(pool, 2, ego=EGO)
        for strategy in STRATEGIES:
            result = _selector(strategy, MATCHED_FIXED_RADIUS).select(
                pool, 2, ego=EGO, rng=np.random.default_rng(1))
            chosen = [actor for actor in result.ids if actor is not None]
            assert result.strategy == strategy
            assert result.selected_count == result.size_cap == reference.selected_count
            assert len(set(chosen)) == len(chosen) <= 2
            assert set(chosen) <= {candidate["actor_id"] for candidate in pool}
            # Every strategy sees the same complete pool, not a smaller one.
            assert result.candidate_ids == reference.candidate_ids
            assert result.pool_size == len(pool)
            assert result.missing_slots == 2 - result.selected_count
            assert len(result.ids) == len(result.records) == len(result.scores) == result.k == 2
        seen_caps.add(reference.selected_count)
    assert seen_caps == {0, 1, 2}


def test_matched_control_changes_how_many_but_not_how_a_strategy_chooses():
    rng = np.random.default_rng(1)
    for _ in range(100):
        pool = _pool(rng, 5)
        fixed = FixedRadiusSelector(25.0).select(pool, 2, ego=EGO)
        # Fixed-radius itself is unchanged, and nearest-k becomes identical to it.
        for strategy in ("fixed_radius_k", "nearest_k"):
            matched = _selector(strategy, MATCHED_FIXED_RADIUS).select(pool, 2, ego=EGO)
            assert matched.ids == fixed.ids
        learned = _selector("learned_k", MATCHED_FIXED_RADIUS).select(pool, 2, ego=EGO)
        natural = _selector("learned_k", "natural").select(pool, 2, ego=EGO)
        assert learned.ids[: learned.size_cap] == natural.ids[: learned.size_cap]


def test_natural_sizes_really_differ_which_is_why_control_is_needed():
    pool = [{"actor_id": 1, "x": 10.0, "y": 0.0}, {"actor_id": 2, "x": 40.0, "y": 0.0}]
    sizes = {
        strategy: _selector(strategy, "natural").select(
            pool, 2, ego=EGO, rng=np.random.default_rng(0)).selected_count
        for strategy in STRATEGIES
    }
    assert sizes == {"learned_k": 2, "fixed_radius_k": 1, "random_k": 2, "nearest_k": 2}


def test_size_control_needs_a_known_mode_and_an_active_selector():
    with pytest.raises(ValueError, match="unknown group_size_control"):
        make_selector("nearest_k", group_size_control="equal")
    with pytest.raises(ValueError, match="active selection mode"):
        make_selector("legacy", group_size_control=MATCHED_FIXED_RADIUS)
    assert isinstance(make_selector("nearest_k"), NearestSelector)


def _turn(x, y, angle):
    return (math.cos(angle) * x - math.sin(angle) * y, math.sin(angle) * x + math.cos(angle) * y)


def test_learned_selector_does_not_depend_on_map_position_or_orientation():
    rng = np.random.default_rng(2)
    selector = LearnedSelector.from_weights(rng.normal(size=len(FEATURE_NAMES)))
    scene = [(tuple(rng.uniform(-40, 40, 2)), tuple(rng.uniform(-10, 10, 2)), rng.uniform(-3, 3))
             for _ in range(5)]
    reference = None
    for angle in np.linspace(0.0, 2 * math.pi, 12, endpoint=False):
        shift = rng.uniform(-500, 500, 2)
        vx, vy = _turn(5.0, 1.0, angle)
        ego = {"actor_id": 999, "x": shift[0], "y": shift[1], "vx": vx, "vy": vy, "yaw": angle}
        pool = []
        for index, (position, velocity, yaw) in enumerate(scene):
            x, y = _turn(*position, angle)
            cvx, cvy = _turn(*velocity, angle)
            pool.append({"actor_id": index, "x": x + shift[0], "y": y + shift[1],
                         "vx": cvx, "vy": cvy, "yaw": yaw + angle})
        result = selector.select(pool, 2, ego=ego)
        if reference is None:
            reference = result
        assert result.ids == reference.ids
        np.testing.assert_allclose(result.scores, reference.scores, atol=1e-9)


def test_learned_selector_can_learn_that_distance_matters():
    rng = np.random.default_rng(3)
    pools = [_pool(rng, 6) for _ in range(300)]
    utilities = [[-math.hypot(c["x"], c["y"]) for c in pool] for pool in pools]
    selector = LearnedSelector().fit(pools[:200], utilities[:200], egos=[EGO] * 200)
    correct = [
        selector.select(pool, 1, ego=EGO).ids[0] == int(np.argmax(utility))
        for pool, utility in zip(pools[200:], utilities[200:])
    ]
    assert np.mean(correct) == 1.0


def test_learned_features_use_only_v2x_message_fields_and_the_ego_state():
    message_fields = {"actor_id", "x", "y", "vx", "vy", "yaw"}

    class OnlyMessageFields(dict):
        def _check(self, key):
            assert key in message_fields | {"valid"}, f"selector read {key!r}"

        def __getitem__(self, key):
            self._check(key)
            return super().__getitem__(key)

        def get(self, key, default=None):
            self._check(key)
            return super().get(key, default)

    pool = [OnlyMessageFields(actor_id=1, x=3.0, y=1.0, vx=1.0, vy=0.0, yaw=0.1)]
    assert LearnedSelector.from_weights([1.0] * 7).select(pool, 2, ego=EGO).ids == (1, None)


def test_old_world_frame_selector_checkpoints_are_rejected(tmp_path):
    old = {"version": 1, "feature_dim": 7, "l2": 1e-6, "weights": np.ones(7), "bias": 0.0}
    with pytest.raises(ValueError, match="must be retrained"):
        LearnedSelector().load_state_dict(old)
    path = tmp_path / "old.npz"
    np.savez(path, **old)
    with pytest.raises(ValueError, match="must be retrained"):
        LearnedSelector.load(path)


def test_selector_checkpoint_round_trip_keeps_the_feature_schema(tmp_path):
    path = tmp_path / "selector.npz"
    LearnedSelector.from_weights(range(1, 8)).save(path)
    restored = LearnedSelector.load(path)
    assert restored.weights.tolist() == list(range(1, 8))
    assert restored.state_dict()["feature_schema"] == "ego_frame_v2"
