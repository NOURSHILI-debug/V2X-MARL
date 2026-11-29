"""CARLA-free tests for replay feasibility evidence capture and comparison."""

from __future__ import annotations

import pytest

from scripts.milestone9.replay_feasibility import (
    RESTORABLE_CLAIM_FIELDS,
    ReplayStateCapture,
    compare_captures,
)


def _capture(capture_id="a", **overrides):
    values = {
        "schema_version": 1,
        "capture_id": capture_id,
        "captured_frame": 10,
        "scenario_seed": 7,
        "actor_ids": (1,),
        "actor_transforms": {"cav_0": {"x": 1.0, "y": 2.0, "yaw": 90.0}},
        "actor_velocities": {"cav_0": {"x": 3.0, "y": 0.0, "z": 0.0}},
        "actor_controls": {"cav_0": {"throttle": 0.2, "brake": 0.0}},
        "routes": {"cav_0": [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]]},
        "traffic_light_states": {"8": "Red"},
        "traffic_manager_state": None,
        "controller_state": {"class": "ObservationHeuristicController"},
        "v2x_state": {"step_index": 0, "in_flight": 0, "rng_state": None},
        "random_stream_states": {"selection_rng": None, "v2x_rng": None},
        "evidence_class": {
            name: ("observed_metadata_only" if name != "traffic_manager_state" else "unavailable")
            for name in RESTORABLE_CLAIM_FIELDS
        },
        "restorable_fields": (),
        "metadata": {"world_snapshot_frame_metadata_only": True},
    }
    values.update(overrides)
    return ReplayStateCapture(**values)


def test_capture_schema_round_trips_and_does_not_claim_snapshot_restore():
    capture = _capture()
    payload = capture.to_dict()
    assert payload["actor_ids"] == (1,)
    assert payload["metadata"]["world_snapshot_frame_metadata_only"] is True
    assert payload["restorable_fields"] == ()


def test_schema_rejects_missing_classifications_and_false_restorable_claims():
    with pytest.raises(ValueError, match="classify every"):
        _capture(evidence_class={})
    with pytest.raises(ValueError, match="serialized_state"):
        _capture(restorable_fields=("actor_transforms",))
    with pytest.raises(ValueError, match="no serialized value"):
        _capture(
            evidence_class={name: ("serialized_state" if name == "traffic_manager_state" else "unavailable")
                            for name in RESTORABLE_CLAIM_FIELDS},
            restorable_fields=("traffic_manager_state",),
        )


def test_compare_reports_missing_and_mismatched_fields_without_equivalence_claim():
    reference = _capture("reference")
    replay = _capture("replay", actor_transforms={"cav_0": {"x": 1.5, "y": 2.0, "yaw": 90.0}}, routes=None)
    result = compare_captures(reference, replay)
    assert not result.equivalent_observations
    assert "routes" in result.missing_fields
    assert "actor_transforms" in result.mismatches
    assert result.proves_restorability is False


def test_equal_observed_values_are_not_proof_of_restorability():
    result = compare_captures(_capture("one"), _capture("two"), fields=("actor_transforms", "actor_velocities"))
    assert result.equivalent_observations
    assert result.proves_restorability is False


def test_comparison_rejects_unknown_field():
    with pytest.raises(ValueError, match="unknown comparison field"):
        compare_captures(_capture(), _capture(), fields=("world_snapshot",))
