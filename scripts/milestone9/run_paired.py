"""Paired teammate-grouping experiment runner for Milestone 9.

Additive infrastructure. Creates a fresh CARLA environment per episode,
applies explicit per-episode seeds (scenario/selection/V2X), runs every
strategy under equivalent scenario configuration with the identical
deterministic controller, and logs standardized artifacts. The controller is
either the observation heuristic (infrastructure pilots) or one frozen
VDN/QMIX/MAPPO checkpoint (the study).

Safety: nothing runs by default. ``--pilot`` runs one pair and ``--run-all``
runs every configured pair. Runs in held-out towns need a frozen protocol.
"""

from __future__ import annotations

import argparse
from itertools import permutations
import json
import math
import random
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from envs.obs_builder import (
    CAND,
    CAND_FEATURES,
    CANDIDATE_RANGE,
    D_MAX,
    EGO,
    M_CANDIDATES,
    OBS_DIM,
    ROUTE,
    V_MAX,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.milestone9.config import (
    Milestone9Config,
    default_config,
    derive_selection_seed,
    derive_v2x_seed,
    episode_id as make_episode_id,
    pair_id as make_pair_id,
)
from scripts.milestone9.logging import (
    DEFAULT_RESULTS_ROOT,
    ExperimentLayout,
    atomic_write_csv,
    atomic_write_json,
    derive_ending_reason,
    make_experiment_id,
    scenario_signature_from_reset,
    selection_summary_from_info,
    sha256_file,
    utc_now_iso,
    v2x_received_from_info,
)
from marl.carla_adapter import inactive_agents
from scripts.milestone9.protocol import (
    ProtocolError,
    authorize_paired_run,
    check_selector_provenance,
    resolve_path,
)
from scripts.milestone9.validate_pair import validate_pair

# CARLA-dependent imports are performed lazily inside runtime functions.


def _jsonable_location(loc: Any) -> Dict[str, float]:
    return {"x": float(loc.x), "y": float(loc.y), "z": float(loc.z)}


def _jsonable_rotation(rot: Any) -> Dict[str, float]:
    return {"pitch": float(rot.pitch), "yaw": float(rot.yaw), "roll": float(rot.roll)}


def _goal_snapshot(goal: Any) -> tuple[Optional[Dict[str, float]], Optional[Dict[str, float]]]:
    """Serialize a CARLA Location goal or a legacy transform-like goal safely."""
    if goal is None:
        return None, None
    location = goal if all(hasattr(goal, key) for key in ("x", "y", "z")) else _safe_attr(goal, "location")
    destination = _jsonable_location(location) if location is not None else None
    rotation = _safe_attr(goal, "rotation")
    orientation = (
        _jsonable_rotation(rotation)
        if rotation is not None and all(hasattr(rotation, key) for key in ("pitch", "yaw", "roll"))
        else None
    )
    return destination, orientation


def _route_points(route: Any) -> List[Dict[str, float]]:
    points = []
    for wp in route or []:
        # A real carla.Waypoint has no x/y; its position is transform.location.
        location = wp if hasattr(wp, "x") else _safe_attr(_safe_attr(wp, "transform"), "location")
        if location is not None and hasattr(location, "x") and hasattr(location, "y"):
            points.append({"x": float(location.x), "y": float(location.y),
                           "z": float(getattr(location, "z", 0.0))})
        elif isinstance(wp, Mapping):
            points.append({
                "x": float(wp.get("x", 0.0)),
                "y": float(wp.get("y", 0.0)),
                "z": float(wp.get("z", 0.0)),
            })
    return points


def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _safe_call(obj: Any, name: str, *args: Any, default: Any = None, **kwargs: Any) -> Any:
    try:
        fn = getattr(obj, name)
        return fn(*args, **kwargs)
    except Exception:
        return default


def _vehicle_descriptor(actor: Any, managed: bool, experiment_agent_id: Optional[str] = None) -> Dict[str, Any]:
    desc: Dict[str, Any] = {
        "managed": bool(managed),
        "type_id": _safe_attr(actor, "type_id"),
        "carla_actor_id_diagnostic": _safe_attr(actor, "id"),
    }
    if experiment_agent_id is not None:
        desc["experiment_agent_id"] = experiment_agent_id
    try:
        tf = actor.get_transform()
        desc["transform"] = {"position": _jsonable_location(tf.location), "orientation": _jsonable_rotation(tf.rotation)}
    except Exception:
        desc["transform"] = None
    try:
        vel = actor.get_velocity()
        desc["velocity_mps"] = {"x": float(vel.x), "y": float(vel.y), "z": float(vel.z)}
        desc["speed_mps"] = math.sqrt(float(vel.x) ** 2 + float(vel.y) ** 2 + float(vel.z) ** 2)
    except Exception:
        desc["velocity_mps"] = None
        desc["speed_mps"] = None
    # best-effort stable-ish attributes
    attrs = {}
    try:
        for key in ("role_name", "color", "base_type", "object_type"):
            if hasattr(actor, "attributes") and actor.attributes is not None and key in actor.attributes:
                attrs[key] = actor.attributes.get(key)
    except Exception:
        attrs = {}
    if attrs:
        desc["attributes"] = attrs
    return desc


def _traffic_light_descriptor(light: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "carla_actor_id_diagnostic": _safe_attr(light, "id"),
        "type_id": _safe_attr(light, "type_id"),
    }
    try:
        tf = light.get_transform()
        d["transform"] = {"position": _jsonable_location(tf.location), "orientation": _jsonable_rotation(tf.rotation)}
    except Exception:
        d["transform"] = None
    try:
        state = _safe_call(light, "get_state")
        d["state"] = str(state) if state is not None else None
    except Exception:
        d["state"] = None
    # best-effort timing/phase info (may be unavailable or not reliable across CARLA APIs/versions)
    timing: Dict[str, Any] = {"available": False, "limitation": "Traffic-light phase/timing not reliably exposed; best-effort fields only."}
    for method, key in (
        ("get_elapsed_time", "elapsed_time_s"),
        ("get_time_is_frozen", "time_is_frozen"),
        ("get_green_time", "green_time_s"),
        ("get_yellow_time", "yellow_time_s"),
        ("get_red_time", "red_time_s"),
    ):
        try:
            val = getattr(light, method)()
            timing[key] = val
            timing["available"] = True
        except Exception:
            pass
    try:
        pole = _safe_call(light, "get_pole_index")
        if pole is not None:
            timing["pole_index"] = pole
            timing["available"] = True
    except Exception:
        pass
    d["timing"] = timing
    return d


def _collect_world_snapshot(env: Any) -> Dict[str, Any]:
    world = _safe_attr(env, "world")
    snap: Dict[str, Any] = {"map_name": _safe_attr(env, "town")}
    try:
        if world is not None:
            carla_map = _safe_call(world, "get_map")
            if carla_map is not None:
                snap["map_name"] = str(getattr(carla_map, "name", snap.get("map_name")))
    except Exception:
        pass
    settings = {}
    try:
        if world is not None:
            ws = _safe_call(world, "get_settings")
            if ws is not None:
                settings = {
                    "synchronous_mode": _safe_attr(ws, "synchronous_mode"),
                    "fixed_delta_seconds": _safe_attr(ws, "fixed_delta_seconds"),
                    "no_rendering_mode": _safe_attr(ws, "no_rendering_mode"),
                }
    except Exception:
        settings = {"error": "unavailable"}
    snap["world_settings"] = settings
    weather = {}
    try:
        if world is not None:
            w = _safe_call(world, "get_weather")
            if w is not None:
                for k in ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "sun_azimuth_angle", "sun_altitude_angle", "fog_density", "fog_distance", "wetness"):
                    if hasattr(w, k):
                        weather[k] = getattr(w, k)
    except Exception:
        weather = {"error": "unavailable"}
    snap["weather"] = weather
    return snap


def _collect_background_and_traffic_lights(env: Any) -> Dict[str, Any]:
    world = _safe_attr(env, "world")
    managed_ids = set()
    try:
        for v in (getattr(env, "vehicles", {}) or {}).values():
            if v is not None and hasattr(v, "id"):
                managed_ids.add(int(v.id))
    except Exception:
        managed_ids = set()
    vehicles = []
    traffic_lights = []
    try:
        if world is not None:
            actors = _safe_call(world, "get_actors")
            if actors is not None:
                for actor in actors.filter("vehicle.*"):
                    aid = int(getattr(actor, "id", -1))
                    vehicles.append(_vehicle_descriptor(actor, managed=aid in managed_ids))
                for tl in actors.filter("traffic.traffic_light*"):
                    traffic_lights.append(_traffic_light_descriptor(tl))
    except Exception as e:
        vehicles = [{"error": f"unavailable: {type(e).__name__}: {e}"}]
        traffic_lights = [{"error": f"unavailable: {type(e).__name__}: {e}"}]
    # deterministic ordering for comparison
    def _vkey(d):
        if not isinstance(d, dict):
            return str(d)
        t = d.get("transform") or {}
        p = (t.get("position") or {}) if isinstance(t, dict) else {}
        return (bool(d.get("managed")), str(d.get("type_id")), round(float(p.get("x", 0.0)), 3), round(float(p.get("y", 0.0)), 3), round(float(p.get("z", 0.0)), 3))
    vehicles_sorted = sorted(vehicles, key=_vkey) if vehicles and isinstance(vehicles[0], dict) else vehicles
    return {
        "managed_vehicle_actor_ids_diagnostic": sorted(list(managed_ids)),
        "vehicles": vehicles_sorted,
        "traffic_lights": traffic_lights,
        "background_capture_note": "Background/unmanaged actors and traffic-light phase are best-effort snapshots at reset; CARLA actor IDs are diagnostic and may be unstable across reloads.",
    }


def collect_initial_scenario(env: Any, reset_info: Mapping[str, Any]) -> Dict[str, Any]:
    agents = list(getattr(env, "agents", []))
    initial_state: Dict[str, Any] = {}
    controlled_agents: Dict[str, Any] = {}
    for aid in agents:
        vehicle = env.vehicles.get(aid)
        if vehicle is None:
            initial_state[aid] = {"missing": True}
            controlled_agents[aid] = {"experiment_agent_id": aid, "missing": True}
            continue
        tf = vehicle.get_transform()
        vel = vehicle.get_velocity()
        speed = math.sqrt(float(vel.x) ** 2 + float(vel.y) ** 2 + float(vel.z) ** 2)
        goal = env.goal.get(aid)
        destination, destination_orientation = _goal_snapshot(goal)
        route = env.route.get(aid)
        per_agent_reset = ((reset_info or {}).get("per_agent") or {}).get(aid, {}) if isinstance(reset_info, Mapping) else {}
        initial_state[aid] = {
            "position": _jsonable_location(tf.location),
            "orientation": _jsonable_rotation(tf.rotation),
            "speed_mps": float(speed),
            "destination": destination,
            "destination_orientation": destination_orientation,
            "route": _route_points(route),
            "route_length_points": len(route or []),
            "route_applied": per_agent_reset.get("route_applied") if isinstance(per_agent_reset, Mapping) else None,
        }
        controlled_agents[aid] = {
            **_vehicle_descriptor(vehicle, managed=True, experiment_agent_id=aid),
            "destination": destination,
            "route_status": {"route_applied": per_agent_reset.get("route_applied") if isinstance(per_agent_reset, Mapping) else None, "route_length_points": len(route or [])},
        }
    sig = scenario_signature_from_reset(reset_info, agents)
    sig.update({
        "agents": agents,
        "n_agents": len(agents),
        "initial_state": initial_state,
        "world": _collect_world_snapshot(env),
        "controlled_agents": controlled_agents,
        "background_and_traffic_lights": _collect_background_and_traffic_lights(env),
        "snapshot_policy": {
            "must_match": [
                "route_applied (overall, strict True boolean)",
                "town/map name and controlled agent identities/count/physical initial states within tolerances",
                "world synchronous_mode/fixed_delta_seconds when present (pair consistency)",
            ],
            "allowed_to_differ": [
                "CARLA actor IDs and diagnostic IDs (unstable, especially across reloads)",
                "strategy and strategy-specific selection/v2x seeds",
            ],
            "diagnostic_only": [
                "background/unmanaged actor full set details (best-effort; may vary)",
                "traffic-light timing/phase details when unavailable or unstable",
                "weather details unless explicitly required by future protocol",
            ],
            "missing_required_invalidates_pair": True,
        },
    })
    return sig


def _safe_float(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    return f


def _candidate_slot_actor_ids(
    selected_records: Sequence[Mapping[str, Any]],
    ego_location: Any,
) -> Optional[List[Any]]:
    """Trace selected actor IDs in the exact frozen builder slot order.

    ``build_observation`` sorts valid, in-range input records by world-frame
    distance then numeric actor ID.  The runner uses this metadata-only mirror
    so persisted artifacts can associate the policy's candidate rows with
    selected teammate identities; policy input and selection are untouched.
    """
    if ego_location is None or not all(hasattr(ego_location, key) for key in ("x", "y")):
        return None
    try:
        ego_x, ego_y = float(ego_location.x), float(ego_location.y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(ego_x) and math.isfinite(ego_y)):
        return None

    sortable: List[Tuple[float, int, Any]] = []
    for record in selected_records:
        try:
            actor_id = record["actor_id"]
            numeric_id = int(actor_id)
            x, y = float(record["x"]), float(record["y"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (bool(record.get("valid", True)) and math.isfinite(x) and math.isfinite(y)):
            continue
        distance = math.hypot(x - ego_x, y - ego_y)
        if distance <= CANDIDATE_RANGE:
            sortable.append((distance, numeric_id, actor_id))
    sortable.sort(key=lambda item: (item[0], item[1]))
    ids = [actor_id for _, _, actor_id in sortable[:M_CANDIDATES]]
    return ids + [None] * (M_CANDIDATES - len(ids))


def _ego_location(env: Any, agent_id: str) -> Any:
    """Return a copy of an agent's current position, or None if unavailable."""
    vehicle = (getattr(env, "vehicles", None) or {}).get(agent_id)
    get_location = getattr(vehicle, "get_location", None)
    if callable(get_location):
        location = get_location()
    else:
        get_transform = getattr(vehicle, "get_transform", None)
        location = _safe_attr(get_transform() if callable(get_transform) else None, "location")
    if location is None or not all(hasattr(location, key) for key in ("x", "y")):
        return None
    return SimpleNamespace(x=float(location.x), y=float(location.y))


def summarize_grouping(step_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize candidate availability and realized group size for an episode.

    Only agents that were still driving count. The first decision is reported
    separately: no message can have arrived at reset, so its pool is empty
    under every strategy.
    """
    active = [
        row for row in step_rows
        if row.get("decision_active") and row.get("selected_count") is not None
    ]
    rows = [row for row in active if not row.get("cold_start")]
    sizes = [int(row["selected_count"]) for row in rows]
    pools = [int(row["candidate_pool_size"] or 0) for row in rows]

    def mean(values: Sequence[float]) -> Optional[float]:
        return float(np.mean(values)) if values else None

    return {
        "decisions": len(rows),
        "cold_start_decisions": len(active) - len(rows),
        "mean_group_size": mean(sizes),
        "mean_candidate_count": mean(pools),
        "candidate_availability": mean([pool > 0 for pool in pools]),
        "selection_frequency": mean([size > 0 for size in sizes]),
        "group_size_counts": {str(size): sizes.count(size) for size in (0, 1, 2)},
        "candidate_count_counts": {
            **{str(count): pools.count(count) for count in (0, 1, 2)},
            "3+": sum(pool >= 3 for pool in pools),
        },
    }


def _extract_observation_summary(
    obs: Any,
    *,
    candidate_slot_actor_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Return auditable, contract-indexed evidence for a policy observation.

    This is logging only: it must mirror ``envs.obs_builder`` rather than
    duplicate a layout offset.  In particular, the candidate block begins
    after the 8-value ego and 6-value route blocks, at index 14.
    """
    try:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    except Exception:
        return {"available": False}
    if arr.size != OBS_DIM:
        return {"available": True, "obs_dim": int(arr.size)}
    candidate_start = EGO + ROUTE
    candidate_stop = candidate_start + CAND
    cand = arr[candidate_start:candidate_stop].reshape(-1, CAND_FEATURES)
    valid = cand[:, 5] > 0.5
    summary = {
        "available": True,
        "obs_dim": int(arr.size),
        "finite": bool(np.all(np.isfinite(arr))),
        "candidate_block_start": candidate_start,
        "candidate_block_stop": candidate_stop,
        # Preserve a complete, normalized record of all 36 values so a future
        # artifact audit can inspect populated slots and zero padding exactly.
        "candidate_block": cand.tolist(),
        "speed_mps": float(arr[0]) * V_MAX,
        "distance_to_goal_m": float(arr[6]) * D_MAX,
        "progress_fraction": float(arr[7]),
        "valid_candidate_count_obs": int(np.count_nonzero(valid)),
        "selected_relative_positions_m": [
            {
                "rel_x_m": float(cand[i, 0]) * 50.0,
                "rel_y_m": float(cand[i, 1]) * 50.0,
                "rel_vx_mps": float(cand[i, 2]) * 30.0,
                "rel_vy_mps": float(cand[i, 3]) * 30.0,
            }
            for i in range(6)
            if bool(valid[i])
        ],
    }
    if candidate_slot_actor_ids is not None:
        slots = list(candidate_slot_actor_ids)
        if len(slots) != M_CANDIDATES:
            raise ValueError(f"candidate_slot_actor_ids must contain {M_CANDIDATES} slots")
        summary["candidate_slot_actor_ids"] = slots
    return summary


def build_controller(cfg: Milestone9Config):
    module_name = cfg.controller.module
    class_name = cfg.controller.class_name
    mod = __import__(module_name, fromlist=[class_name])
    cls = getattr(mod, class_name)
    params = dict(cfg.controller.parameters)
    if cfg.controller.is_marl:
        params["checkpoint_path"] = str(resolve_path(params["checkpoint_path"]))
    return cls(**params)


def build_v2x_config(cfg: Milestone9Config):
    from envs.v2x_channel import V2XConfig

    return V2XConfig(
        range_m=float(cfg.v2x.communication_range_m),
        delay_steps=int(cfg.v2x.delay_steps),
        loss_prob=float(cfg.v2x.packet_loss),
    )


def create_env(cfg: Milestone9Config, strategy: str, scenario_seed: int, selection_seed: int, v2x_seed: int, learned_selector_override=None):
    from envs.carla_env import CarlaMultiAgentEnv

    learned_selector = learned_selector_override
    if strategy == "learned_k" and learned_selector is None:
        learned_selector = _load_learned_selector(cfg)[0]

    env = CarlaMultiAgentEnv(
        town=cfg.environment.town,
        n_agents=cfg.environment.n_agents,
        host=cfg.host,
        port=cfg.port,
        tm_port=cfg.tm_port,
        seed=int(scenario_seed),
        selection_mode=strategy,
        selection_k=int(cfg.environment.selection_k),
        selection_radius_m=float(cfg.environment.selection_radius_m),
        group_size_control=cfg.environment.group_size_control,
        selection_seed=int(selection_seed),
        candidate_source=cfg.environment.candidate_source,
        v2x_config=build_v2x_config(cfg),
        v2x_seed=int(v2x_seed),
        v2x_broadcasters=cfg.v2x.broadcasters,
        learned_selector=learned_selector,
        spawn_mode=cfg.environment.spawn_mode,
        spawn_cluster_max_distance=float(cfg.environment.spawn_cluster_max_distance_m),
        max_steps=int(cfg.environment.max_steps),
        traffic_density=int(cfg.environment.traffic_density),
        traffic_exclusion_radius_m=float(cfg.environment.traffic_exclusion_radius_m or 15.0),
        obs_profile=cfg.environment.obs_profile,
    )
    return env


def _load_learned_selector(cfg: Milestone9Config):
    """Verify and load the explicitly frozen checkpoint and provenance."""
    return load_verified_selector(cfg.learned_selector)


def load_verified_selector(learned):
    """Load a trained selector after checking both hashes and its provenance."""
    from grouping import LearnedSelector

    learned.validate(required=True)
    checkpoint = resolve_path(learned.checkpoint_path).resolve()
    provenance = resolve_path(learned.provenance_path).resolve()
    for path, expected, label in (
        (checkpoint, learned.checkpoint_sha256, "checkpoint"),
        (provenance, learned.provenance_sha256, "training provenance"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"learned_k {label} not found: {path}")
        actual = sha256_file(path)
        if actual.lower() != expected.lower():
            raise ValueError(f"learned_k {label} SHA-256 mismatch: expected {expected}, got {actual}")
    with provenance.open("r", encoding="utf-8") as stream:
        provenance_record = json.load(stream)
    if provenance_record.get("status") != "trained" or provenance_record.get("evaluation_data_used") is not False:
        raise ValueError("learned_k provenance must declare trained status and evaluation_data_used=false")
    selector = LearnedSelector.load(checkpoint)
    if not np.any(selector.weights):
        raise ValueError("learned_k checkpoint is untrained: every feature weight is zero")
    return selector, {
        "strategy": "learned_k",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "provenance_path": str(provenance),
        "provenance_sha256": sha256_file(provenance),
        "selector_config": {"feature_dim": selector.feature_dim, "l2": selector.l2},
        "training_provenance": provenance_record,
    }


def _episode_ended(terminated: Mapping[str, bool], truncated: Mapping[str, bool], info: Mapping[str, Any]) -> bool:
    """Return true only for a shared team boundary.

    CarlaMultiAgentEnv marks an agent terminated when that individual reaches
    its goal, while it marks every agent terminated for shared termination
    (team goal, collision, off-road, or team-stuck) and every agent truncated
    for the shared horizon. Thus any per-agent flag is insufficient here.
    Only the termination dictionaries carry the precise shared boundary here:
    ``info["off_road"]`` also reports a transient single-agent off-road state
    before the environment's consecutive-step termination threshold is met.
    """
    del info
    team_terminated = bool(terminated) and all(bool(value) for value in terminated.values())
    team_truncated = bool(truncated) and all(bool(value) for value in truncated.values())
    return team_terminated or team_truncated


def _decision_v2x_received(env: Any, agent_id: str) -> Optional[Dict[str, Any]]:
    """Snapshot inbox telemetry aligned with the observation used for action."""
    meta = getattr(env, "_last_candidate_meta", {}).get(agent_id)
    if isinstance(meta, Mapping):
        return {
            "count": int(meta.get("received_count", 0)),
            "sender_ids": list(meta.get("received_ids", ())),
            "ages": list(meta.get("received_ages", ())),
        }
    if getattr(env, "candidate_source", None) == "v2x":
        return {"count": 0, "sender_ids": [], "ages": []}
    return None


def run_episode(
    cfg: Milestone9Config,
    *,
    experiment_id: str,
    scenario_seed: int,
    episode_index: int,
    strategy: str,
    controller: Any,
    layout: Optional[ExperimentLayout] = None,
    learned_selector_override=None,
) -> Dict[str, Any]:
    ep_id = make_episode_id(experiment_id, scenario_seed, episode_index, strategy)
    p_id = make_pair_id(experiment_id, scenario_seed, episode_index)
    selection_seed = int(derive_selection_seed(cfg, scenario_seed, episode_index, strategy))
    v2x_seed = int(derive_v2x_seed(cfg, scenario_seed, episode_index, strategy))
    realized = {
        "scenario_seed": int(scenario_seed),
        "selection_seed": selection_seed,
        "v2x_seed": v2x_seed,
        "reset_seed": int(scenario_seed),
    }

    episode_record: Dict[str, Any] = {
        "episode_id": ep_id,
        "pair_id": p_id,
        "strategy": strategy,
        # The full training history is stored once, in metadata/learned_selector.json.
        "selector_provenance": (
            {key: value for key, value in _load_learned_selector(cfg)[1].items()
             if key != "training_provenance"}
            if strategy == "learned_k" and learned_selector_override is None
            else {"strategy": strategy, "source": "training_vector_override" if learned_selector_override is not None else "configured_baseline"}
        ),
        "group_size_control": cfg.environment.group_size_control,
        "episode_index": int(episode_index),
        "scenario_seed": int(scenario_seed),
        "selection_seed": selection_seed,
        "v2x_seed": v2x_seed,
        "realized_seeds": realized,
        "execution_status": "running",
        "failure_reason": None,
        "config": cfg.to_dict(),
        "controller": cfg.controller.identity(),
        "environment": {
            "carla_version": cfg.carla_version,
            "town": cfg.environment.town,
            "n_agents": cfg.environment.n_agents,
            "episode_horizon": cfg.environment.max_steps,
        },
        "v2x_config": cfg.to_dict().get("v2x"),
        "created_utc": utc_now_iso(),
        "lifecycle": {
            "isolation_protocol": "fresh_env_per_episode_create_reset_close",
            "live_carla_isolation_verified": False,
            "readiness_gate": "live_carla_verification_required",
            "cleanup_attempted": False,
            "cleanup_status": "not_attempted",
            "cleanup_error": None,
            "close_called": False,
        },
        "persistence": {"status": "pending", "error": None, "artifacts_present": False},
    }

    step_rows: List[Dict[str, Any]] = []
    env = None
    obs = None
    info = {}
    terminated = {f"cav_{i}": False for i in range(cfg.environment.n_agents)}
    truncated = {f"cav_{i}": False for i in range(cfg.environment.n_agents)}
    rewards = {}
    team_reward_total = 0.0
    team_reward_steps = 0
    arrival_steps: Dict[str, Optional[int]] = {}
    team_episode_ended = False
    try:
        env = create_env(cfg, strategy, scenario_seed, selection_seed, v2x_seed,
                         learned_selector_override=learned_selector_override)
        tm_lease = getattr(env, "tm_lease", None)
        if tm_lease is not None:
            episode_record["lifecycle"]["traffic_manager_ownership"] = tm_lease.diagnostics()
        initial_actor_inventory = getattr(env, "_initial_actor_inventory", None)
        if initial_actor_inventory is not None:
            episode_record["lifecycle"]["initial_actor_inventory"] = initial_actor_inventory
        obs, reset_info = env.reset(seed=int(scenario_seed))
        info = dict(reset_info or {})
        episode_record["reset_info"] = info
        episode_record["initial_scenario"] = collect_initial_scenario(env, info)
        episode_record["agents_order"] = list(getattr(env, "agents", []))
        arrival_steps = {aid: None for aid in episode_record["agents_order"]}

        # Strict route-validity precondition (do not proceed with an invalid route).
        route_applied = (episode_record.get("initial_scenario") or {}).get("route_applied", info.get("route_applied"))
        per_agent_reset = ((episode_record.get("initial_scenario") or {}).get("per_agent_reset")) or (info.get("per_agent") or {})
        per_agent_route_ok = True
        if isinstance(per_agent_reset, Mapping) and per_agent_reset:
            for aid, pdata in per_agent_reset.items():
                if isinstance(pdata, Mapping) and "route_applied" in pdata and pdata.get("route_applied") is not True:
                    per_agent_route_ok = False
                    break
        if type(route_applied) is not bool or route_applied is not True or not per_agent_route_ok:
            raise RuntimeError(
                f"Route validity precondition failed: route_applied={route_applied!r}, "
                f"per_agent_route_ok={per_agent_route_ok}, per_agent_reset={per_agent_reset}"
            )

        max_steps = int(getattr(env, "max_steps", cfg.environment.max_steps))
        # Run until environment termination/truncation. Do not add a conflicting cap.
        for step_idx in range(1, max_steps + 1):
            # Capture the selector result paired with the observation used to
            # choose this action. env.step() refreshes _last_selection for the
            # next observation, so reading it after step would mislabel rows.
            decision_obs = obs
            decision_selections = {}
            decision_v2x = {}
            decision_inactive = set(inactive_agents(env))
            # The selection used these positions. After the step, the vehicles
            # have moved, so a later position could reorder the slots.
            decision_locations = {}
            for aid in episode_record["agents_order"]:
                decision_v2x[aid] = _decision_v2x_received(env, aid)
                decision_locations[aid] = _ego_location(env, aid)
            for aid, selected in getattr(env, "_last_selection", {}).items():
                if selected is None:
                    continue
                decision_selections[aid] = {
                    "strategy": selected.strategy,
                    "candidate_ids": list(getattr(selected, "candidate_ids", ())),
                    "candidate_count": selected.pool_size,
                    "pool_size": selected.pool_size,
                    "selected_ids": list(selected.ids),
                    "selected_count": selected.selected_count,
                    "selected_group_size": selected.selected_count,
                    "missing_slots": selected.missing_slots,
                    "scores": list(selected.scores),
                    "selection_seed": getattr(env, "selection_seed", selection_seed),
                    "radius_m": getattr(getattr(env, "_selector", None), "radius_m", None),
                    "size_cap": selected.size_cap,
                    "records": selected.selected_records(),
                }
            actions: Dict[str, int] = {}
            masks: Dict[str, Any] = {}
            if hasattr(controller, "act_team"):
                # A MARL policy needs every agent at once. Errors are not
                # hidden: a missing mask must fail the episode, not weaken it.
                masks = dict(env.action_masks())
                actions = controller.act_team(
                    episode_record["agents_order"], decision_obs, masks, decision_inactive
                )
            else:
                for aid in episode_record["agents_order"]:
                    a_obs = decision_obs.get(aid)
                    mask = None
                    try:
                        # derive mask from env if available for logging accuracy
                        env_masks = env.action_masks()
                        mask = env_masks.get(aid)
                    except Exception:
                        mask = None
                    masks[aid] = mask
                    actions[aid] = (
                        int(controller.act(a_obs, action_mask=mask))
                        if a_obs is not None
                        else 0
                    )

            obs, rewards, terminated, truncated, info = env.step(actions)
            info = dict(info or {})
            team_reward = info.get("team_reward")
            if team_reward is not None:
                team_reward_total += float(team_reward)
                team_reward_steps += 1

            per_agent = info.get("per_agent", {}) or {}
            for aid in episode_record["agents_order"]:
                pa = per_agent.get(aid, {}) or {}
                if pa.get("goal_reached") and arrival_steps.get(aid) is None:
                    arrival_steps[aid] = pa.get("arrival_step", info.get("steps"))
                sel = decision_selections.get(aid, selection_summary_from_info(pa))
                recv = decision_v2x.get(aid)
                if recv is None:
                    recv = v2x_received_from_info(pa)
                selected_records = sel.get("records", [])
                slot_ids = _candidate_slot_actor_ids(selected_records, decision_locations[aid])
                step_rows.append({
                    "episode_id": ep_id,
                    "pair_id": p_id,
                    "strategy": strategy,
                    "step": int(info.get("steps", step_idx)),
                    "agent_id": aid,
                    "decision_active": aid not in decision_inactive,
                    "cold_start": step_idx == 1,
                    "group_size_control": cfg.environment.group_size_control,
                    "size_cap": sel.get("size_cap"),
                    "route_progress": _safe_float(pa.get("route_progress")),
                    "action": int(actions.get(aid, 0)),
                    "action_mask": list(masks.get(aid)) if masks.get(aid) is not None else None,
                    "selected_candidate_ids": sel.get("selected_ids", []),
                    "selected_scores": sel.get("scores"),
                    "candidate_ids": sel.get("candidate_ids", []),
                    "selection_seed": sel.get("selection_seed"),
                    "selection_radius_m": sel.get("radius_m"),
                    "grouping_strategy": sel.get("strategy", strategy),
                    "candidate_pool_size": sel.get("pool_size"),
                    "selected_count": sel.get("selected_count"),
                    "selected_group_size": sel.get("selected_group_size", sel.get("selected_count")),
                    "missing_slots": sel.get("missing_slots"),
                    "valid_candidate_count": sel.get("selected_count"),
                    "v2x_received_count": recv.get("count"),
                    "v2x_received_ids": recv.get("sender_ids", []),
                    "v2x_received_ages": recv.get("ages", []),
                    "reward": _safe_float((rewards or {}).get(aid)),
                    "terminated": bool((terminated or {}).get(aid, False)),
                    "truncated": bool((truncated or {}).get(aid, False)),
                    "goal_reached": bool(pa.get("goal_reached", False)),
                    "collision": bool(pa.get("collision", False)),
                    "off_road": bool(pa.get("off_road", False)),
                    "stuck": bool(pa.get("stuck", False)),
                    "stop_reason": pa.get("stop_reason"),
                    "arrival_step": pa.get("arrival_step"),
                    "observation_summary": _extract_observation_summary(
                        (decision_obs or {}).get(aid), candidate_slot_actor_ids=slot_ids
                    ),
                })

            if _episode_ended(terminated or {}, truncated or {}, info):
                team_episode_ended = True
                break

        if not team_episode_ended:
            raise RuntimeError(
                "environment reached the runner horizon without a shared team termination or truncation"
            )

        ending_reason = derive_ending_reason(info, getattr(env, "max_steps", cfg.environment.max_steps))
        team_terminated = bool(terminated) and all(bool(value) for value in terminated.values())
        team_truncated = bool(truncated) and all(bool(value) for value in truncated.values())
        final_agents = [
            (info.get("per_agent") or {}).get(aid) or {} for aid in episode_record["agents_order"]
        ]
        progress = [_safe_float(agent.get("route_progress")) for agent in final_agents]
        episode_record.update({
            "execution_status": "success",
            "grouping_metrics": summarize_grouping(step_rows),
            "termination": {
                "ended": True,
                "team_terminated": team_terminated,
                "team_truncated": team_truncated,
                "ending_reason": ending_reason,
                "steps": int(info.get("steps", len({r['step'] for r in step_rows}))),
                "success": bool(info.get("success", False)),
                "collision": bool(info.get("collision", False)),
                "off_road": bool(info.get("off_road", False)),
                "stuck": bool(info.get("stuck", False)),
                "timeout": ending_reason == "timeout",
            },
            "arrival_steps": arrival_steps,
            "team_metrics": {
                "team_reward_total": float(team_reward_total),
                "team_reward_mean_step": (float(team_reward_total) / team_reward_steps) if team_reward_steps else 0.0,
                "min_ttc_s": _safe_float(info.get("min_ttc")),
                "jerk_mps3": _safe_float(info.get("jerk")),
                "duration_steps": int(info.get("steps", 0)),
                # Mean distance covered along the route. Never mixed with the
                # all-or-nothing share of agents that reached their goal.
                "route_progress": (
                    float(np.mean(progress)) if progress and None not in progress else None
                ),
                "agent_goal_fraction": float(
                    np.mean([bool(agent.get("goal_reached")) for agent in final_agents])
                ),
            },
            "communication_metrics": {
                "v2x_episode": info.get("v2x"),
                "candidate_source": cfg.environment.candidate_source,
            },
            "per_agent_final": (info.get("per_agent") or {}),
            "completed_utc": utc_now_iso(),
        })
    except Exception as e:
        episode_record.update({
            "execution_status": "failed",
            "failure_reason": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "completed_utc": utc_now_iso(),
            "termination": episode_record.get("termination") or {"ended": False},
        })
    finally:
        # Explicit lifecycle/cleanup handling: failure invalidates the episode/pair.
        if env is not None:
            episode_record["lifecycle"]["cleanup_attempted"] = True
            episode_record["lifecycle"]["close_called"] = True
            try:
                cleanup_result = env.close()
                if isinstance(cleanup_result, Mapping):
                    episode_record["lifecycle"]["cleanup_diagnostics"] = cleanup_result
                    episode_record["lifecycle"]["cleanup_status"] = cleanup_result.get("cleanup_status", "unverified")
                    episode_record["lifecycle"]["live_carla_isolation_verified"] = bool(
                        cleanup_result.get("isolation_verified", False)
                    )
                    if episode_record["lifecycle"]["cleanup_status"] != "success":
                        cleanup_msg = "Cleanup verification did not pass"
                        prior_failure = episode_record.get("failure_reason")
                        episode_record["execution_status"] = "failed"
                        episode_record["failure_reason"] = (
                            f"{prior_failure}; {cleanup_msg}" if prior_failure else cleanup_msg
                        )
                else:
                    # CARLA-free/legacy adapters that expose only close() retain
                    # the existing non-live lifecycle contract.
                    episode_record["lifecycle"]["cleanup_status"] = "success"
            except Exception as cleanup_exc:
                episode_record["lifecycle"]["cleanup_status"] = "failed"
                episode_record["lifecycle"]["cleanup_error"] = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                cleanup_msg = f"Cleanup failure: {episode_record['lifecycle']['cleanup_error']}"
                if episode_record.get("execution_status") == "success":
                    episode_record["execution_status"] = "failed"
                    episode_record["failure_reason"] = cleanup_msg
                else:
                    prev = episode_record.get("failure_reason")
                    episode_record["failure_reason"] = f"{prev}; {cleanup_msg}" if prev else cleanup_msg
                # preserve traceback of original failure; attach cleanup traceback separately
                episode_record["cleanup_traceback"] = traceback.format_exc()
        else:
            episode_record["lifecycle"]["cleanup_status"] = "skipped"

    # Persist episode artifacts if layout provided (best-effort; persistence failures recorded)
    episode_record["step_log_count"] = len(step_rows)
    if layout is not None:
        ep_json = layout.paths["episodes"] / f"{ep_id}.json"
        steps_csv = layout.paths["episodes"] / f"{ep_id}_steps.csv"
        raw_json = layout.paths["raw"] / f"{ep_id}_raw.json"
        persistence_errors = []
        csv_rows = []
        try:
            # Prepare step rows (stringify complex fields for CSV)
            for r in step_rows:
                row = dict(r)
                for k, v in list(row.items()):
                    if isinstance(v, (list, dict)):
                        row[k] = json.dumps(v, sort_keys=True, default=str)
                csv_rows.append(row)
            fieldnames = list(csv_rows[0].keys()) if csv_rows else [
                "episode_id", "pair_id", "strategy", "step", "agent_id", "decision_active",
                "cold_start", "group_size_control", "size_cap", "route_progress",
                "action", "action_mask",
                "grouping_strategy", "candidate_ids", "candidate_pool_size", "selected_candidate_ids",
                "selected_scores", "selection_seed", "selection_radius_m", "selected_count",
                "selected_group_size", "missing_slots",
                "valid_candidate_count", "v2x_received_count", "v2x_received_ids", "v2x_received_ages",
                "reward", "terminated", "truncated", "goal_reached", "collision", "off_road", "stuck",
                "stop_reason", "arrival_step", "observation_summary",
            ]
            atomic_write_csv(steps_csv, csv_rows, fieldnames=fieldnames)
            episode_record["artifacts"] = {
                "episode_json": str(ep_json),
                "steps_csv": str(steps_csv),
                "raw_json": str(raw_json),
            }
            # Provisional success if writes below complete and files exist.
            episode_record["persistence"] = {"status": "success", "error": None, "artifacts_present": True}
            atomic_write_json(ep_json, {k: v for k, v in episode_record.items() if k != "traceback"})
            atomic_write_json(raw_json, episode_record)
            missing = [str(p) for p in (ep_json, steps_csv, raw_json) if not Path(p).exists()]
            if missing:
                persistence_errors.append(f"missing artifacts after write: {missing}")
        except Exception as pe:
            persistence_errors.append(f"{type(pe).__name__}: {pe}")

        if persistence_errors:
            episode_record["persistence"] = {"status": "failed", "error": "; ".join(persistence_errors), "artifacts_present": False}
            pmsg = f"Persistence failure: {'; '.join(persistence_errors)}"
            if episode_record.get("execution_status") == "success":
                episode_record["execution_status"] = "failed"
                episode_record["failure_reason"] = pmsg
            else:
                prev = episode_record.get("failure_reason")
                episode_record["failure_reason"] = f"{prev}; {pmsg}" if prev else pmsg
            episode_record["artifacts"] = episode_record.get("artifacts") or {
                "episode_json": str(ep_json),
                "steps_csv": str(steps_csv),
                "raw_json": str(raw_json),
            }
            # Best-effort: write/update records with failure reflected (may rewrite/replace).
            try:
                if not Path(steps_csv).exists():
                    atomic_write_csv(steps_csv, csv_rows, fieldnames=fieldnames if 'fieldnames' in locals() else None)
            except Exception:
                pass
            try:
                atomic_write_json(ep_json, {k: v for k, v in episode_record.items() if k != "traceback"})
            except Exception:
                pass
            try:
                atomic_write_json(raw_json, episode_record)
            except Exception:
                pass

        # Register files and manifest (best-effort). Checksums reflect final written content.
        try:
            if Path(ep_json).exists():
                layout.register_file(ep_json, "episode", extra={"episode_id": ep_id, "pair_id": p_id, "strategy": strategy})
            if Path(steps_csv).exists():
                layout.register_file(steps_csv, "episode_steps", extra={"episode_id": ep_id, "rows": len(csv_rows)})
            if Path(raw_json).exists():
                layout.register_file(raw_json, "raw_episode", extra={"episode_id": ep_id, "status": episode_record.get("execution_status")})
            layout.register_episode({
                "episode_id": ep_id,
                "pair_id": p_id,
                "strategy": strategy,
                "scenario_seed": scenario_seed,
                "episode_index": episode_index,
                "execution_status": episode_record.get("execution_status"),
                "ending_reason": (episode_record.get("termination") or {}).get("ending_reason"),
                "steps": (episode_record.get("termination") or {}).get("steps"),
                "persistence_status": (episode_record.get("persistence") or {}).get("status"),
                "cleanup_status": (episode_record.get("lifecycle") or {}).get("cleanup_status"),
            })
            layout.save_manifest()
        except Exception:
            # best-effort: do not discard in-memory record
            pass
    else:
        episode_record["steps"] = step_rows
        episode_record["persistence"] = {"status": "in_memory", "error": None, "artifacts_present": False}

    return episode_record


def choose_strategy_order(strategies: Sequence[str], rng: random.Random, counterbalanced: bool, pair_index: int) -> List[str]:
    strategies = list(strategies)
    if counterbalanced:
        # Cycle through every order. Two strategies simply alternate. With
        # three, reversing the list would always run the middle one second.
        orders = list(permutations(strategies))
        return list(orders[pair_index % len(orders)])
    if rng is not None:
        shuffled = list(strategies)
        rng.shuffle(shuffled)
        return shuffled
    return strategies


MAX_PAIR_ATTEMPTS = 3
MAX_CONSECUTIVE_FAILED_PAIRS = 2


def _failed_to_run(pair_record: Mapping[str, Any]) -> bool:
    """True if any episode of a pair could not be run or saved.

    Only such pairs may be retried, because this does not depend on how well
    anyone drove. A pair that ran but failed validation is never repeated.
    """
    episodes = pair_record.get("episodes") or {}
    return not episodes or any(
        episode.get("execution_status") != "success" for episode in episodes.values()
    )


def run_paired_experiment(
    cfg: Milestone9Config,
    *,
    experiment_id: Optional[str] = None,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    strategy_order_seed: int = 0,
    counterbalance_order: bool = True,
    layout: Optional[ExperimentLayout] = None,
    pilot: bool = False,
    resume: bool = False,
) -> Dict[str, Any]:
    """Run every requested pair and save it as soon as it finishes.

    With ``resume=True``, an existing experiment with the same configuration
    continues. Finished pairs are kept and pairs that failed to run are
    retried, up to ``MAX_PAIR_ATTEMPTS`` times. If the experiment does not
    exist yet, it is started.
    """
    cfg = cfg.validate() if not isinstance(cfg, Milestone9Config) else cfg
    if pairs is None:
        pairs = [(int(s), int(ep)) for s in cfg.seeds.scenario_seeds for ep in range(cfg.episodes_per_seed)]
    if not pairs:
        raise ValueError("At least one pair (scenario_seed, episode_index) is required")
    # Every check below runs before any output is created or CARLA is used.
    frozen = authorize_paired_run(cfg, pairs, pilot=pilot)
    learned_identity = None
    if "learned_k" in cfg.strategies:
        _, learned_identity = _load_learned_selector(cfg)
        if frozen is not None:
            check_selector_provenance(frozen, cfg, learned_identity["training_provenance"])
    # One controller is reused for all episodes and strategies.
    controller = build_controller(cfg)
    if experiment_id is None:
        if resume:
            raise ValueError("resuming needs an explicit experiment_id")
        experiment_id = make_experiment_id(cfg.to_dict(), label=cfg.experiment_label)
    resuming = False
    if layout is None:
        existing = Path(results_root) / experiment_id / "metadata" / "config.json"
        resuming = bool(resume and existing.is_file())
        if resuming:
            saved = json.loads(existing.read_text(encoding="utf-8"))
            if saved != json.loads(json.dumps(cfg.to_dict())):
                raise ValueError(
                    f"cannot resume {experiment_id}: its saved configuration is different"
                )
            layout = ExperimentLayout.reopen(Path(results_root), experiment_id)
        else:
            layout = ExperimentLayout(Path(results_root), experiment_id)
    # Explicitly mark running state and persist config/metadata.
    layout.update_status("running", experiment_id=experiment_id, phase="resume" if resuming else "start")
    layout.save_manifest()
    cfg_path = layout.paths["metadata"] / "config.json"
    if not resuming:
        atomic_write_json(cfg_path, cfg.to_dict())
        layout.register_file(cfg_path, "config")
    if learned_identity is not None and not resuming:
        selector_path = layout.paths["metadata"] / "learned_selector.json"
        atomic_write_json(selector_path, learned_identity)
        layout.register_file(selector_path, "learned_selector_provenance", extra={
            "checkpoint_sha256": learned_identity["checkpoint_sha256"],
            "provenance_sha256": learned_identity["provenance_sha256"],
            "strategy": "learned_k",
        })
    layout.save_manifest()

    order_rng = random.Random(int(strategy_order_seed))
    pair_results = []
    consecutive_failures = 0
    interrupted = False
    fatal_error = None
    try:
        for pair_index, (scenario_seed, episode_index) in enumerate(pairs):
            p_id = make_pair_id(experiment_id, scenario_seed, episode_index)
            # Drawn even for pairs that are kept, so resuming cannot change
            # the order used by later pairs.
            order = choose_strategy_order(cfg.strategies, order_rng, counterbalance_order, pair_index)
            attempt = 1
            if resuming:
                saved_path = layout.paths["summaries"] / f"{p_id}.json"
                if saved_path.is_file():
                    saved_pair = json.loads(saved_path.read_text(encoding="utf-8"))
                    if (not _failed_to_run(saved_pair)
                            or int(saved_pair.get("attempt", 1)) >= MAX_PAIR_ATTEMPTS):
                        pair_results.append(saved_pair)
                        continue
                attempt = layout.set_aside_pair(p_id) + 1
            episodes = []
            pair_record: Dict[str, Any] = {
                "pair_id": p_id,
                "attempt": attempt,
                "scenario_seed": int(scenario_seed),
                "episode_index": int(episode_index),
                "strategy_order": list(order),
                "episodes": {},
                "validation": None,
                "valid_for_analysis": False,
                "created_utc": utc_now_iso(),
            }
            for strategy in order:
                ep = run_episode(
                    cfg,
                    experiment_id=experiment_id,
                    scenario_seed=int(scenario_seed),
                    episode_index=int(episode_index),
                    strategy=strategy,
                    controller=controller,
                    layout=layout,
                )
                episodes.append(ep)
                pair_record["episodes"][strategy] = {
                    "episode_id": ep.get("episode_id"),
                    "execution_status": ep.get("execution_status"),
                    "ending_reason": (ep.get("termination") or {}).get("ending_reason"),
                    "artifact_episode_json": (ep.get("artifacts") or {}).get("episode_json"),
                    "persistence_status": (ep.get("persistence") or {}).get("status"),
                    "cleanup_status": (ep.get("lifecycle") or {}).get("cleanup_status"),
                }

            episodes_by_strategy = {ep.get("strategy"): ep for ep in episodes if ep.get("pair_id") == p_id}
            pair_eps = [episodes_by_strategy.get(strategy) for strategy in cfg.strategies]
            if len(pair_eps) == len(cfg.strategies) and all(pair_eps):
                validations = [
                    validate_pair(pair_eps[0], candidate, require_live_isolation=True)
                    for candidate in pair_eps[1:]
                ]
                combined_issues = [issue for validation in validations for issue in validation.to_dict().get("issues", [])]
                pair_record["validation"] = {"valid": all(v.valid for v in validations), "issues": combined_issues, "comparisons": [v.to_dict() for v in validations]}
                pair_record["valid_for_analysis"] = bool(pair_record["validation"]["valid"])
                if any(ep.get("execution_status") != "success" for ep in pair_eps):
                    pair_record["valid_for_analysis"] = False
            else:
                pair_record["validation"] = {"valid": False, "issues": [{"category": "infrastructure_failure", "field": "pair", "message": "Missing episode records"}]}
                pair_record["valid_for_analysis"] = False

            pair_results.append(pair_record)
            # persist pair summary incrementally
            pair_path = layout.paths["summaries"] / f"{p_id}.json"
            atomic_write_json(pair_path, pair_record)
            layout.register_file(pair_path, "pair_summary", extra={"pair_id": p_id})
            layout.save_manifest()
            consecutive_failures = consecutive_failures + 1 if _failed_to_run(pair_record) else 0
            if consecutive_failures >= MAX_CONSECUTIVE_FAILED_PAIRS and pair_index + 1 < len(pairs):
                raise RuntimeError(
                    f"{consecutive_failures} pairs in a row failed to run, so CARLA may have "
                    "stopped. Restart CARLA, then run the same command with --resume."
                )
    except Exception as e:
        interrupted = True
        fatal_error = f"{type(e).__name__}: {e}"
    finally:
        all_pairs_processed = len(pair_results) == len(pairs)
        pairs_valid = sum(1 for p in pair_results if p.get("valid_for_analysis"))
        all_pairs_valid = all_pairs_processed and pairs_valid == len(pairs) and len(pairs) > 0
        all_episode_success = bool(pair_results) and not any(_failed_to_run(p) for p in pair_results)
        summary = {
            "experiment_id": experiment_id,
            "created_utc": utc_now_iso(),
            "updated_utc": utc_now_iso(),
            "config": cfg.to_dict(),
            "pairs_requested": [{"scenario_seed": s, "episode_index": e} for s, e in pairs],
            "pairs": pair_results,
            "episodes_count": sum(len(p.get("episodes") or {}) for p in pair_results),
            "pairs_failed_to_run": sum(1 for p in pair_results if _failed_to_run(p)),
            "pairs_processed": len(pair_results),
            "pairs_valid_for_analysis": pairs_valid,
            "all_pairs_processed": all_pairs_processed,
            "all_pairs_valid_for_analysis": all_pairs_valid,
            "interrupted": interrupted,
            "fatal_error": fatal_error,
        }
        try:
            summary_path = layout.paths["summaries"] / "experiment_summary.json"
            atomic_write_json(summary_path, summary)
            layout.register_file(summary_path, "experiment_summary")
        except Exception:
            pass

        if interrupted or not all_pairs_processed:
            final_status = "incomplete" if interrupted else "failed"
            layout.update_status(final_status, experiment_id=experiment_id, pairs=len(pair_results), fatal_error=fatal_error)
        elif all_pairs_valid and all_episode_success:
            layout.update_status("completed", experiment_id=experiment_id, pairs=len(pair_results), all_pairs_valid_for_analysis=True)
        else:
            layout.update_status(
                "failed",
                experiment_id=experiment_id,
                pairs=len(pair_results),
                pairs_valid_for_analysis=pairs_valid,
                all_pairs_valid_for_analysis=False,
                reason="one_or_more_pairs_invalid_or_episodes_failed",
            )
        try:
            layout.save_manifest()
        except Exception:
            pass
    return summary


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run paired teammate-grouping episodes. Choose --pilot, --run-all or --dry-run-config."
    )
    p.add_argument("--config-json", type=str, default=None, help="Path to Milestone9Config JSON. Defaults to baseline config.")
    p.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT), help="Results root (default results/milestone9).")
    p.add_argument("--experiment-id", type=str, default=None, help="Explicit experiment ID (must not exist/non-empty).")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Run exactly one small pilot pair (requires explicit intent).")
    mode.add_argument("--run-all", action="store_true", help="Run every pair in the configuration (long; needs CARLA).")
    mode.add_argument("--dry-run-config", action="store_true", help="Validate and print resolved config/pair plan, do not run CARLA.")
    p.add_argument("--resume", action="store_true",
                   help="With --run-all and --experiment-id: continue that experiment, or start it if it does not exist.")
    p.add_argument("--scenario-seed", type=int, default=7, help="Scenario seed for pilot pair.")
    p.add_argument("--episode-index", type=int, default=0, help="Episode index for pilot pair.")
    p.add_argument("--strategy-order-seed", type=int, default=0, help="Seed for strategy-order randomization when not counterbalanced.")
    p.add_argument("--randomize-order", action="store_true", help="Randomize strategy order instead of counterbalancing.")
    args = p.parse_args(argv)
    if args.resume and not (args.run_all and args.experiment_id):
        p.error("--resume needs --run-all and --experiment-id")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            cfg = Milestone9Config.from_dict(json.load(f))
    else:
        cfg = default_config()

    pairs = None
    if args.pilot:
        pairs = [(int(args.scenario_seed), int(args.episode_index))]
    elif not (args.dry_run_config or args.run_all):
        print("Refusing to run: choose --pilot (one pair), --run-all (every pair) or --dry-run-config.", file=sys.stderr)
        return 2

    if args.dry_run_config:
        plan = {
            "config": cfg.to_dict(),
            "pairs": pairs or [(int(s), int(ep)) for s in cfg.seeds.scenario_seeds for ep in range(cfg.episodes_per_seed)],
            "note": "Dry run only; no CARLA launched.",
        }
        print(json.dumps(plan, indent=2, default=str))
        return 0

    try:
        summary = run_paired_experiment(
            cfg,
            experiment_id=args.experiment_id,
            results_root=Path(args.results_root),
            pairs=pairs,
            strategy_order_seed=int(args.strategy_order_seed),
            counterbalance_order=not bool(args.randomize_order),
            pilot=bool(args.pilot),
            resume=bool(args.resume),
        )
    except ProtocolError as exc:
        print(f"Protocol error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: summary.get(key) for key in (
        "experiment_id", "pairs_processed", "pairs_valid_for_analysis",
        "pairs_failed_to_run", "episodes_count", "fatal_error",
    )}, indent=2))
    # Invalid pairs are kept as evidence and excluded by the analysis, so only
    # an unfinished experiment counts as a failed command.
    return 0 if summary.get("all_pairs_processed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
