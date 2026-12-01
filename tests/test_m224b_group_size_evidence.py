from __future__ import annotations

from grouping import FixedRadiusSelector, NearestSelector
from scripts.train_carla_marl import _count_selection_evidence


def _candidate(actor_id, x, y=0.0):
    return {"actor_id": actor_id, "x": x, "y": y}


def test_candidate_pool_sizes_zero_one_two_and_more_than_k_are_counted_without_filling():
    selector = NearestSelector()
    selections = [
        selector.select([], k=2),
        selector.select([_candidate(10, 1.0)], k=2),
        selector.select([_candidate(10, 1.0), _candidate(11, 2.0)], k=2),
        selector.select([_candidate(10, 1.0), _candidate(11, 2.0),
                         _candidate(12, 3.0), _candidate(13, 4.0)], k=2),
    ]

    evidence = _count_selection_evidence(selections)

    assert [selection.pool_size for selection in selections] == [0, 1, 2, 4]
    assert [selection.selected_count for selection in selections] == [0, 1, 2, 2]
    assert [selection.missing_slots for selection in selections] == [2, 1, 0, 0]
    assert evidence == {
        "candidate_decisions": 4,
        "candidate_pool_available_steps": 3,
        "candidate_pool_size_0": 1,
        "candidate_pool_size_1": 1,
        "candidate_pool_size_2": 1,
        "candidate_pool_size_3_plus": 1,
        "group_size_0": 1,
        "group_size_1": 1,
        "group_size_2": 2,
    }


def test_radius_boundary_is_inclusive_and_equal_distance_ties_use_actor_id():
    selector = FixedRadiusSelector(radius_m=25.0)
    pool = [
        _candidate(12, 25.0),
        _candidate(30, 0.0, 25.01),
        _candidate(9, -25.0),
        _candidate(4, 24.0),
    ]

    selected = selector.select(pool, k=2)

    assert selected.candidate_ids == (12, 30, 9, 4)
    assert selected.ids == (4, 9)
    assert selected.selected_count == 2
    assert selected.pool_size == 4
    assert selected.scores == (24.0, 25.0)
