"""Shared helpers for the Phase-1 CARLA measurements (P1.1-P1.3).

Scratch-only module: it imports the project's environment read-only and never
writes outside ``research/phase1_carla``. All functions take explicit seeds so
every measurement can be repeated and audited.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = Path(__file__).resolve().parent / "results"

# Study configuration copied from configs/m224b_main_mappo.json (read-only use).
STUDY_CONFIG = REPO_ROOT / "configs" / "m224b_main_mappo.json"
TOWN = "Town03"
N_AGENTS = 4
OBS_DIM = 56
N_ACTIONS = 6
MAX_STEPS = 300
SIM_DT = 0.05
DECISION_DT = 0.2
TICKS_PER_STEP = 4
CANDIDATE_RANGE_M = 50.0
SELECTION_K = 2
SELECTION_RADIUS_M = 25.0
SPAWN_CLUSTER_MAX_M = 45.0

BACKGROUND_BLUEPRINT = "vehicle.audi.a2"


# --------------------------------------------------------------------------
# metadata / IO


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() in {".py", ".json", ".jsonl", ".csv", ".md", ".txt"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return "UNAVAILABLE"


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def base_metadata(stage: str) -> dict:
    scripts = ("common.py", "run_baseline.py", "run_density.py",
               "run_road_features.py", "make_report.py")
    return {
        "stage": stage,
        "created_utc": utc_now(),
        "source_hashes": {
            name: sha256_file(Path(__file__).resolve().parent / name) for name in scripts
        },
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_porcelain": git("status", "--porcelain=v1"),
        "study_config": str(STUDY_CONFIG.relative_to(REPO_ROOT)),
        "study_config_sha256": sha256_file(STUDY_CONFIG),
        "town": TOWN,
        "n_agents": N_AGENTS,
        "obs_dim": OBS_DIM,
        "n_actions": N_ACTIONS,
        "max_steps": MAX_STEPS,
        "selection_mode": "nearest_k",
        "selection_k": SELECTION_K,
        "selection_radius_m": SELECTION_RADIUS_M,
        "candidate_range_m": CANDIDATE_RANGE_M,
        "sim_dt_s": SIM_DT,
        "decision_dt_s": DECISION_DT,
        "ticks_per_step": TICKS_PER_STEP,
        "background_blueprint": BACKGROUND_BLUEPRINT,
        "controller": "controllers.observation_heuristic.ObservationHeuristicController",
        "controller_scope": "env runtime measurement only; not a policy-performance claim",
    }


def carla_client(town: str = TOWN, timeout: float = 120.0):
    import carla

    client = carla.Client("localhost", 2000)
    client.set_timeout(timeout)
    world = client.get_world()
    current = world.get_map().name.split("/")[-1]
    if current != town:
        world = client.load_world(town)
        world = client.get_world()
    if world.get_map().name.split("/")[-1] != town:
        raise RuntimeError(f"CARLA did not load {town}")
    return client, world


def ensure_town(town: str = TOWN) -> dict:
    """Load Town03 with a generous timeout before the env's 30 s client is used."""
    client, world = carla_client(town)
    return {
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "map": world.get_map().name,
        "exe": r"C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe",
    }


def env_kwargs(seed: int, max_steps: int = MAX_STEPS) -> dict:
    from envs.v2x_channel import V2XConfig

    return {
        "town": TOWN,
        "n_agents": N_AGENTS,
        "host": "localhost",
        "port": 2000,
        "tm_port": 18000,
        "seed": int(seed),
        "selection_mode": "nearest_k",
        "selection_k": SELECTION_K,
        "selection_seed": int(seed),
        "selection_radius_m": SELECTION_RADIUS_M,
        "candidate_source": "v2x",
        "v2x_config": V2XConfig(
            range_m=CANDIDATE_RANGE_M, loss_prob=0.0, delay_steps=0
        ),
        "v2x_seed": int(seed),
        "v2x_broadcasters": "cavs_and_background",
        "spawn_mode": "cluster",
        "spawn_cluster_max_distance": SPAWN_CLUSTER_MAX_M,
        "max_steps": int(max_steps),
    }


def make_env(seed: int, max_steps: int = MAX_STEPS):
    from envs.carla_env import CarlaMultiAgentEnv

    return CarlaMultiAgentEnv(**env_kwargs(seed, max_steps))


def episode_controller():
    from controllers.observation_heuristic import ObservationHeuristicController

    return ObservationHeuristicController()


# --------------------------------------------------------------------------
# background traffic (scratch prototype, never registered with the env)


def _loc_distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class BackgroundTraffic:
    """Spawns TM-driven background vehicles and per-vehicle collision sensors.

    The environment never owns these actors: the caller must call :meth:`close`
    before ``env.close()``/``env.reset()`` and record the cleanup result.
    """

    def __init__(self, env, seed: int, density: int):
        import carla

        self.carla = carla
        self.env = env
        self.seed = int(seed)
        self.density = int(density)
        self.vehicles: list = []
        self.vehicle_ids: set[int] = set()
        self.spawn_failures: list[dict] = []
        self.requested = int(density)
        self.initial_transforms: list[dict] = []
        self.sensor_events: list[dict] = []
        self._sensors: dict[int, Any] = {}
        self._lock = threading.Lock()
        self._bp = env.world.get_blueprint_library().find(BACKGROUND_BLUEPRINT)
        self._rng = random.Random(seed * 1000 + density)

    # -- spawn ------------------------------------------------------------
    def spawn(self) -> dict:
        try:
            return self._spawn()
        except BaseException:
            # A partial spawn must not leak actors into the next episode.
            self.close()
            raise

    def _spawn(self) -> dict:
        world = self.env.world
        spawn_points = list(world.get_map().get_spawn_points())
        cav_locs = [vehicle.get_location() for vehicle in self.env.vehicles.values()]
        occupied = list(cav_locs)

        # Deterministic candidate ordering: shuffle with the episode seed, then
        # prefer points close to the CAV cluster (they must be able to enter the
        # 50 m candidate range), never within 8 m of an existing actor.
        points = list(spawn_points)
        self._rng.shuffle(points)
        points.sort(key=lambda sp: min(_loc_distance(sp.location, loc) for loc in cav_locs))
        selected: list = []
        for sp in points:
            if len(selected) >= self.requested:
                break
            if min(_loc_distance(sp.location, loc) for loc in cav_locs) > 80.0:
                continue
            if any(_loc_distance(sp.location, loc) < 8.0 for loc in occupied):
                continue
            if any(_loc_distance(sp.location, s.location) < 8.0 for s in selected):
                continue
            selected.append(sp)

        # A shortfall is a spawn failure: we asked for N vehicles and fewer
        # points were eligible inside the 80 m band around the CAV cluster.
        for index in range(len(selected), self.requested):
            self.spawn_failures.append(
                {"index": index, "error": "no_eligible_spawn_point_within_80m_band"}
            )

        for index, transform in enumerate(selected):
            actor = None
            try:
                actor = world.try_spawn_actor(self._bp, transform)
            except Exception as exc:  # pragma: no cover - live CARLA only
                self.spawn_failures.append(
                    {"index": index, "error": f"{type(exc).__name__}: {exc}"}
                )
            if actor is None:
                self.spawn_failures.append(
                    {"index": index, "error": "try_spawn_actor returned None",
                     "location": [transform.location.x, transform.location.y]}
                )
                continue
            actor.set_autopilot(True, int(self.env.tm_lease.port))
            if hasattr(actor, "set_target_velocity"):
                actor.set_target_velocity(self.carla.Vector3D(0.0, 0.0, 0.0))
            self.vehicles.append(actor)
            self.vehicle_ids.add(int(actor.id))
            self.initial_transforms.append(
                {
                    "order": index,
                    "actor_id": int(actor.id),
                    "blueprint": BACKGROUND_BLUEPRINT,
                    "x": float(transform.location.x),
                    "y": float(transform.location.y),
                    "z": float(transform.location.z),
                    "yaw": float(transform.rotation.yaw),
                }
            )

        # One settle tick so the actors are visible in the world before the
        # measured loop (excluded from the step timings below).
        if self.vehicles:
            world.tick()
        self._attach_collision_sensors()
        return {
            "requested": self.requested,
            "spawned": len(self.vehicles),
            "spawn_failures": len(self.spawn_failures),
            "spawn_failure_details": self.spawn_failures,
            "initial_transforms": self.initial_transforms,
        }

    def _attach_collision_sensors(self) -> None:
        bp = self.env.world.get_blueprint_library().find("sensor.other.collision")
        for vehicle in list(self.vehicles):
            try:
                sensor = self.env.world.spawn_actor(
                    bp, self.carla.Transform(), attach_to=vehicle
                )
                sensor.listen(
                    lambda event, vid=int(vehicle.id): self._on_collision(vid, event)
                )
                self._sensors[int(vehicle.id)] = sensor
            except Exception as exc:  # pragma: no cover - live CARLA only
                self.spawn_failures.append(
                    {"sensor_for": int(vehicle.id),
                     "error": f"{type(exc).__name__}: {exc}"}
                )

    def _on_collision(self, vehicle_id: int, event) -> None:  # pragma: no cover
        other = getattr(event, "other_actor", None)
        with self._lock:
            self.sensor_events.append(
                {
                    "background_actor_id": int(vehicle_id),
                    "other_actor_id": int(getattr(other, "id", -1)),
                    "frame": getattr(event, "frame", None),
                }
            )

    def events(self) -> list[dict]:
        with self._lock:
            return list(self.sensor_events)

    # -- teardown ---------------------------------------------------------
    def close(self) -> dict:
        errors: list[str] = []
        for vehicle_id, sensor in list(self._sensors.items()):
            try:
                sensor.stop()
            except Exception as exc:
                errors.append(f"sensor stop {vehicle_id}: {type(exc).__name__}: {exc}")
            try:
                sensor.destroy()
            except Exception as exc:
                errors.append(f"sensor destroy {vehicle_id}: {type(exc).__name__}: {exc}")
            self._sensors.pop(vehicle_id, None)
        self.env.world.tick()

        destroyed = 0
        for vehicle in list(self.vehicles):
            try:
                if vehicle.destroy():
                    destroyed += 1
            except Exception as exc:
                errors.append(
                    f"vehicle destroy {getattr(vehicle, 'id', '?')}: "
                    f"{type(exc).__name__}: {exc}"
                )
        self.vehicles.clear()
        self.env.world.tick()

        # ``world.get_actor(id)`` is served from a stale client-side cache in
        # this build (it keeps returning destroyed actors), so verify absence
        # against the authoritative live actor list.
        remaining: list[int] = []
        verification_ticks = 0
        watched = sorted(self.vehicle_ids)
        for _attempt in range(5):
            present = {int(actor.id) for actor in self.env.world.get_actors()}
            remaining = [actor_id for actor_id in watched if actor_id in present]
            if not remaining:
                break
            self.env.world.tick()
            verification_ticks += 1
        self.vehicle_ids.clear()
        return {
            "destroyed_vehicles": destroyed,
            "remaining_actor_ids": remaining,
            "verification_ticks": verification_ticks,
            "cleanup_ok": not remaining and not errors,
            "errors": errors,
        }


# --------------------------------------------------------------------------
# per-decision records and summaries


def collect_decision(info: dict, cav_ids: dict[str, int], background_ids: set[int],
                     step: int) -> list[dict]:
    """One record per agent for the most recent decision."""
    rows: list[dict] = []
    per_agent = info.get("per_agent", {})
    for agent_id, details in per_agent.items():
        selection = details.get("selection")
        if selection is None:
            rows.append({"step": step, "agent_id": agent_id, "active": False})
            continue
        pool = [int(actor_id) for actor_id in (selection.get("candidate_ids") or [])]
        selected = [
            int(actor_id) for actor_id in (selection.get("selected_ids") or [])
            if actor_id is not None
        ]
        other_cavs = {int(v) for a, v in cav_ids.items() if a != agent_id}
        rows.append(
            {
                "step": step,
                "agent_id": agent_id,
                "active": True,
                "pool_size": int(selection.get("pool_size", len(pool))),
                "selected_count": int(selection.get("selected_count", len(selected))),
                "pool_ids": pool,
                "selected_ids": selected,
                "other_cavs_visible": int(other_cavs.issubset(pool)),
                "background_candidates": int(len(set(pool) & background_ids)),
                "size_cap": selection.get("size_cap"),
            }
        )
    return rows


def summarise_pools(rows: Iterable[dict]) -> dict:
    active = [row for row in rows if row.get("active")]
    n = len(active)
    if n == 0:
        return {"agent_decisions": 0}
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    selected = {0: 0, 1: 0, 2: 0}
    all_cavs = 0
    with_bg = 0
    for row in active:
        pool = int(row["pool_size"])
        bucket = 3 if pool >= 3 else pool
        counts[bucket] += 1
        selected[min(int(row["selected_count"]), 2)] += 1
        all_cavs += int(row["other_cavs_visible"])
        with_bg += int(row["background_candidates"] > 0)
    return {
        "agent_decisions": n,
        "pool_0": counts[0],
        "pool_1": counts[1],
        "pool_2": counts[2],
        "pool_3_plus": counts[3],
        "pool_0_pct": 100.0 * counts[0] / n,
        "pool_1_pct": 100.0 * counts[1] / n,
        "pool_2_pct": 100.0 * counts[2] / n,
        "pool_3_plus_pct": 100.0 * counts[3] / n,
        "all_three_cavs_pct": 100.0 * all_cavs / n,
        "with_background_candidate_pct": 100.0 * with_bg / n,
        "selected_0": selected[0],
        "selected_1": selected[1],
        "selected_2": selected[2],
        "max_pool": max(int(row["pool_size"]) for row in active),
    }


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def timing_summary(seconds: Sequence[float]) -> dict:
    return {
        "n": len(seconds),
        "mean_ms": 1000.0 * statistics.fmean(seconds) if seconds else float("nan"),
        "p50_ms": 1000.0 * percentile(seconds, 0.50),
        "p95_ms": 1000.0 * percentile(seconds, 0.95),
        "max_ms": 1000.0 * max(seconds) if seconds else float("nan"),
    }


def classify_exit(info: dict | None, steps_done: int, max_steps: int,
                  collision_any: bool) -> str:
    """Single label for why an episode stopped, from recorded info fields.

    The environment only sets ``info["ending_reason"]`` on some paths, so this
    derives a stable label from the per-agent stop reasons plus the collision
    flag. It never invents a value: if nothing matches, it says so.
    """
    if collision_any:
        return "collision"
    per_agent = (info or {}).get("per_agent", {})
    reasons = [details.get("stop_reason") for details in per_agent.values()]
    if reasons and all(reason == "goal" for reason in reasons):
        return "goal"
    if "stuck" in reasons:
        return "stuck"
    if "off_road" in reasons:
        return "off_road"
    if steps_done >= max_steps:
        return "max_steps"
    if any(reason == "blocked" for reason in reasons):
        return "blocked"
    return "unclassified"


__all__ = [
    "BACKGROUND_BLUEPRINT",
    "BackgroundTraffic",
    "CANDIDATE_RANGE_M",
    "DECISION_DT",
    "MAX_STEPS",
    "N_AGENTS",
    "N_ACTIONS",
    "OBS_DIM",
    "OUT_ROOT",
    "REPO_ROOT",
    "SELECTION_K",
    "SELECTION_RADIUS_M",
    "SIM_DT",
    "SPAWN_CLUSTER_MAX_M",
    "STUDY_CONFIG",
    "TICKS_PER_STEP",
    "TOWN",
    "atomic_json",
    "base_metadata",
    "carla_client",
    "collect_decision",
    "ensure_town",
    "env_kwargs",
    "episode_controller",
    "git",
    "make_env",
    "percentile",
    "sha256_file",
    "summarise_pools",
    "timing_summary",
    "utc_now",
    "write_csv",
]
