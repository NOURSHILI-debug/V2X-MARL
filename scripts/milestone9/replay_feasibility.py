"""CARLA-free capture/comparison schema for M2.12 replay feasibility audits.

Captured actor/world values are observations only. This module deliberately has
no restore method and never treats a matching snapshot as proof of replay.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

RESTORABLE_CLAIM_FIELDS = (
    "actor_transforms", "actor_velocities", "actor_controls", "routes",
    "traffic_light_states", "traffic_manager_state", "controller_state",
    "v2x_state", "random_stream_states",
)


@dataclass(frozen=True)
class ReplayStateCapture:
    """One observed state with explicit evidence class per subsystem."""

    schema_version: int
    capture_id: str
    captured_frame: int | None
    scenario_seed: int | None
    actor_ids: tuple[int, ...] | None
    actor_transforms: Mapping[str, Any] | None
    actor_velocities: Mapping[str, Any] | None
    actor_controls: Mapping[str, Any] | None
    routes: Mapping[str, Any] | None
    traffic_light_states: Mapping[str, Any] | None
    traffic_manager_state: Mapping[str, Any] | None
    controller_state: Mapping[str, Any] | None
    v2x_state: Mapping[str, Any] | None
    random_stream_states: Mapping[str, Any] | None
    evidence_class: Mapping[str, str]
    restorable_fields: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> "ReplayStateCapture":
        if self.schema_version != 1 or not self.capture_id:
            raise ValueError("capture requires schema_version=1 and a capture_id")
        if set(self.evidence_class) != set(RESTORABLE_CLAIM_FIELDS):
            raise ValueError("evidence_class must classify every replay subsystem")
        allowed = {"observed_metadata_only", "serialized_state", "unavailable"}
        if any(value not in allowed for value in self.evidence_class.values()):
            raise ValueError("unknown replay evidence class")
        for name in self.restorable_fields:
            if name not in RESTORABLE_CLAIM_FIELDS:
                raise ValueError(f"unknown restorable field {name!r}")
            if self.evidence_class.get(name) != "serialized_state":
                raise ValueError(f"{name} cannot be called restorable without serialized_state evidence")
            if getattr(self, name) is None:
                raise ValueError(f"restorable field {name} has no serialized value")
        if self.actor_ids is not None and len(self.actor_ids) != len(set(self.actor_ids)):
            raise ValueError("actor_ids must be unique")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class ReplayComparison:
    equivalent_observations: bool
    missing_fields: tuple[str, ...]
    mismatches: Mapping[str, Any]
    compared_fields: tuple[str, ...]
    proves_restorability: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_captures(
    reference: ReplayStateCapture,
    replay: ReplayStateCapture,
    *,
    fields: Sequence[str] = RESTORABLE_CLAIM_FIELDS,
    abs_tol: float = 1e-6,
) -> ReplayComparison:
    """Compare captured values; an equal comparison never proves restorability."""
    reference.validate()
    replay.validate()
    missing: list[str] = []
    mismatches: dict[str, Any] = {}
    compared: list[str] = []
    for name in fields:
        if name not in RESTORABLE_CLAIM_FIELDS:
            raise ValueError(f"unknown comparison field {name!r}")
        left, right = getattr(reference, name), getattr(replay, name)
        if left is None or right is None:
            missing.append(name)
            continue
        compared.append(name)
        if not _equivalent(left, right, abs_tol):
            mismatches[name] = {"reference": left, "replay": right}
    return ReplayComparison(
        equivalent_observations=not missing and not mismatches,
        missing_fields=tuple(missing), mismatches=mismatches,
        compared_fields=tuple(compared), proves_restorability=False,
    )


def _equivalent(left: Any, right: Any, tolerance: float) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_equivalent(left[k], right[k], tolerance) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equivalent(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return math.isfinite(float(left)) and math.isfinite(float(right)) and abs(float(left) - float(right)) <= tolerance
    return left == right


def capture_environment_metadata(env: Any, *, capture_id: str, controller: Any = None) -> ReplayStateCapture:
    """Capture available observations; classify non-serializable simulator state honestly."""
    actors = getattr(env, "vehicles", {}) or {}
    transforms, velocities, controls, routes = {}, {}, {}, {}
    for agent_id, actor in actors.items():
        transform = actor.get_transform()
        location, rotation = transform.location, transform.rotation
        transforms[agent_id] = {
            "actor_id": int(actor.id),
            "location": {axis: float(getattr(location, axis)) for axis in ("x", "y", "z")},
            "rotation": {axis: float(getattr(rotation, axis)) for axis in ("pitch", "yaw", "roll")},
        }
        velocity = actor.get_velocity()
        velocities[agent_id] = {axis: float(getattr(velocity, axis)) for axis in ("x", "y", "z")}
        try:
            control = actor.get_control()
            controls[agent_id] = {key: getattr(control, key) for key in (
                "throttle", "steer", "brake", "hand_brake", "reverse", "manual_gear_shift", "gear"
            )}
        except (AttributeError, RuntimeError):
            controls[agent_id] = None
        route = getattr(env, "route", {}).get(agent_id)
        if route is not None:
            routes[agent_id] = [
                [float(wp.transform.location.x), float(wp.transform.location.y), float(wp.transform.location.z)]
                for wp in route
            ]
    world = getattr(env, "world", None)
    snapshot = world.get_snapshot() if world is not None else None
    frame = int(snapshot.frame) if snapshot is not None else None
    traffic_lights = {}
    if world is not None:
        for light in world.get_actors().filter("traffic.traffic_light*"):
            try:
                traffic_lights[str(int(light.id))] = str(light.get_state())
            except (AttributeError, RuntimeError):
                continue
    v2x = getattr(env, "_v2x_channel", None)
    tm = getattr(env, "tm", None)
    available = {
        "actor_transforms": transforms or None,
        "actor_velocities": velocities or None,
        "actor_controls": controls or None,
        "routes": routes or None,
        "traffic_light_states": traffic_lights or None,
        "traffic_manager_state": None,
        "controller_state": ({"class": type(controller).__qualname__} if controller is not None else None),
        "v2x_state": ({
            "step_index": int(v2x.step_index), "episode_stats": v2x.episode_stats(),
            "in_flight": int(v2x.in_flight), "rng_state": None,
        } if v2x is not None else None),
        "random_stream_states": {
            "selection_rng": None,
            "v2x_rng": None,
            "python_spawn_rng": None,
            "traffic_manager_seed": getattr(env, "seed", None),
        },
    }
    evidence = {name: ("observed_metadata_only" if available[name] is not None else "unavailable") for name in RESTORABLE_CLAIM_FIELDS}
    # Snapshot frame is metadata, never a restorable state token.
    return ReplayStateCapture(
        schema_version=1, capture_id=capture_id, captured_frame=frame,
        scenario_seed=getattr(env, "seed", None),
        actor_ids=tuple(sorted(int(actor.id) for actor in actors.values())) if actors else None,
        actor_transforms=available["actor_transforms"], actor_velocities=available["actor_velocities"],
        actor_controls=available["actor_controls"], routes=available["routes"],
        traffic_light_states=available["traffic_light_states"],
        traffic_manager_state=available["traffic_manager_state"],
        controller_state=available["controller_state"], v2x_state=available["v2x_state"],
        random_stream_states=available["random_stream_states"], evidence_class=evidence,
        restorable_fields=(), metadata={"world_snapshot_frame_metadata_only": frame is not None,
                                       "traffic_manager_available": tm is not None},
    ).validate()


__all__ = [
    "RESTORABLE_CLAIM_FIELDS", "ReplayComparison", "ReplayStateCapture",
    "capture_environment_metadata", "compare_captures",
]
