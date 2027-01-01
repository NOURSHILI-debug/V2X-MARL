"""P1.2 - background-traffic scratch prototype (0, 5, 10, 20 TM vehicles).

Scratch-only: background vehicles are spawned here, never by ``envs/``. They are
not owned by the environment, so this script destroys them and their collision
sensors after every episode and records the cleanup result.

Run (CARLA already running):
    python research/phase1_carla/run_density.py
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common


def _position_table(env, step: int, background_ids: set[int], include_background: bool) -> list[dict]:
    rows = []
    for agent, vehicle in env.vehicles.items():
        transform = vehicle.get_transform()
        velocity = vehicle.get_velocity()
        rows.append(
            {
                "step": step,
                "kind": "cav",
                "agent_id": agent,
                "actor_id": int(vehicle.id),
                "x": float(transform.location.x),
                "y": float(transform.location.y),
                "speed_mps": float(velocity.length()),
            }
        )
    if include_background:
        for actor_id in sorted(background_ids):
            actor = env.world.get_actor(int(actor_id))
            if actor is None:
                continue
            transform = actor.get_transform()
            velocity = actor.get_velocity()
            rows.append(
                {
                    "step": step,
                    "kind": "background",
                    "agent_id": None,
                    "actor_id": int(actor_id),
                    "x": float(transform.location.x),
                    "y": float(transform.location.y),
                    "speed_mps": float(velocity.length()),
                }
            )
    return rows


def _classify(item_id: int, cav_ids: set[int], bg_ids: set[int]) -> str:
    if item_id in bg_ids:
        return "background"
    if item_id in cav_ids:
        return "cav"
    return "other"


def run_episode(env, seed: int, density: int, steps: int, trace_background: bool):
    controller = common.episode_controller()
    reset_started = time.perf_counter()
    obs, reset_info = env.reset(seed=seed, selection_seed=seed, v2x_seed=seed)
    reset_seconds = time.perf_counter() - reset_started

    cav_ids = {int(vehicle.id) for vehicle in env.vehicles.values()}
    cav_by_agent = {agent: int(vehicle.id) for agent, vehicle in env.vehicles.items()}
    initial_cavs = [
        {
            "agent_id": agent,
            "actor_id": int(vehicle.id),
            "x": float(vehicle.get_transform().location.x),
            "y": float(vehicle.get_transform().location.y),
            "yaw": float(vehicle.get_transform().rotation.yaw),
        }
        for agent, vehicle in env.vehicles.items()
    ]

    traffic = common.BackgroundTraffic(env, seed, density)
    spawn_started = time.perf_counter()
    spawn_report = traffic.spawn() if density > 0 else {
        "requested": 0, "spawned": 0, "spawn_failures": 0,
        "spawn_failure_details": [], "initial_transforms": [],
    }
    spawn_seconds = time.perf_counter() - spawn_started
    bg_ids = set(traffic.vehicle_ids)

    step_seconds: list[float] = []
    controller_seconds: list[float] = []
    decision_rows: list[dict] = []
    positions: list[dict] = []
    last_info: dict | None = None
    terminated: dict = {agent: False for agent in env.agents}
    truncated: dict = {agent: False for agent in env.agents}
    steps_done = 0
    try:
        for step_index in range(1, int(steps) + 1):
            masks = env.action_masks()
            actions = {}
            for agent in env.agents:
                started = time.perf_counter()
                actions[agent] = controller.act(obs[agent], masks[agent])
                controller_seconds.append(time.perf_counter() - started)

            step_started = time.perf_counter()
            obs, rewards, terminated, truncated, info = env.step(actions)
            step_seconds.append(time.perf_counter() - step_started)
            last_info = info
            steps_done = step_index

            for row in common.collect_decision(info, cav_by_agent, bg_ids, step_index):
                row["action"] = actions.get(row["agent_id"])
                decision_rows.append(row)
            include_bg = density > 0 and (trace_background or step_index % 5 == 1)
            positions.extend(_position_table(env, step_index, bg_ids, include_bg))

            if all(terminated.values()) or any(truncated.values()):
                break
    finally:
        cav_events = {
            agent: list(env.monitor.collision_events.get(agent, []))
            for agent in env.agents
        } if env.monitor is not None else {}
        bg_events = traffic.events()
        traffic_cleanup = traffic.close()

    wall_seconds = sum(step_seconds)
    pool_rows = [row for row in decision_rows if row.get("active")]

    cav_collisions = {"background": 0, "cav": 0, "other": 0}
    cav_event_rows = []
    for agent, events in cav_events.items():
        for event in events:
            kind = _classify(int(event.get("other_actor_id", -1)), cav_ids, bg_ids)
            cav_collisions[kind] += 1
            cav_event_rows.append(
                {"source": "cav", "agent_id": agent, "other_kind": kind, **event}
            )
    bg_collisions = {"background": 0, "cav": 0, "other": 0}
    bg_event_rows = []
    for event in bg_events:
        kind = _classify(int(event.get("other_actor_id", -1)), cav_ids, bg_ids)
        bg_collisions[kind] += 1
        bg_event_rows.append(
            {"source": "background", **event, "other_kind": kind}
        )

    episode = {
        "seed": seed,
        "density": density,
        "steps": steps_done,
        "sim_seconds": steps_done * common.DECISION_DT,
        "sim_ticks": steps_done * common.TICKS_PER_STEP,
        "reset_seconds": reset_seconds,
        "spawn_seconds": spawn_seconds,
        "step_wall_seconds": wall_seconds,
        "episode_wall_seconds": wall_seconds + reset_seconds + spawn_seconds,
        "decisions_per_second": steps_done / wall_seconds if wall_seconds > 0 else None,
        "sim_seconds_per_wall_second": (steps_done * common.DECISION_DT) / wall_seconds
        if wall_seconds > 0 else None,
        "step_timing": common.timing_summary(step_seconds),
        "controller_timing": common.timing_summary(controller_seconds),
        "ending_reason": (last_info or {}).get("ending_reason"),
        "exit_reason": common.classify_exit(
            last_info, steps_done, int(steps), bool((last_info or {}).get("collision"))
        ),
        "goal_reached": (last_info or {}).get("goal_reached"),
        "collision_any": (last_info or {}).get("collision"),
        "per_agent_stop_reason": {
            agent: details.get("stop_reason")
            for agent, details in (last_info or {}).get("per_agent", {}).items()
        },
        "pool": common.summarise_pools(pool_rows),
        "spawn": spawn_report,
        "traffic_cleanup": traffic_cleanup,
        "cav_collisions": cav_collisions,
        "background_collisions": bg_collisions,
        "cav_collision_events": cav_event_rows,
        "background_collision_events": bg_event_rows,
        "initial_cavs": initial_cavs,
        "tm_seed": seed,
        "synchronous_mode": True,
        "fixed_delta_seconds": common.SIM_DT,
        "initial_background_transforms": spawn_report["initial_transforms"],
    }
    return episode, decision_rows, positions


def _pool_sequences(decision_rows: list[dict]) -> dict[str, list[int]]:
    sequences: dict[str, list[int]] = {}
    for row in decision_rows:
        if not row.get("active"):
            continue
        sequences.setdefault(row["agent_id"], []).append(int(row["pool_size"]))
    return sequences


def _compare_runs(first: dict, second: dict) -> dict:
    initial_a = {(row["agent_id"]): (row["x"], row["y"], row["yaw"]) for row in first["episode"]["initial_cavs"]}
    initial_b = {(row["agent_id"]): (row["x"], row["y"], row["yaw"]) for row in second["episode"]["initial_cavs"]}
    cav_delta = 0.0
    for agent in sorted(initial_a):
        if agent in initial_b:
            cav_delta = max(
                cav_delta,
                math.dist(initial_a[agent][:2], initial_b[agent][:2]),
            )

    bg_a = [(row["x"], row["y"], row["yaw"]) for row in first["episode"]["initial_background_transforms"]]
    bg_b = [(row["x"], row["y"], row["yaw"]) for row in second["episode"]["initial_background_transforms"]]
    bg_initial_max = (
        max((math.dist(a[:2], b[:2]) for a, b in zip(bg_a, bg_b)), default=0.0)
        if len(bg_a) == len(bg_b) else None
    )

    def positions_by_agent(samples: list[dict]) -> dict[str, list[tuple[float, float]]]:
        out: dict[str, list[tuple[float, float]]] = {}
        for row in samples:
            if row["kind"] != "cav":
                continue
            out.setdefault(row["agent_id"], []).append((row["x"], row["y"]))
        return out

    pos_a = positions_by_agent(first["positions"])
    pos_b = positions_by_agent(second["positions"])
    per_agent_delta = {}
    first_divergence = None
    for agent in sorted(pos_a):
        if agent not in pos_b:
            continue
        limit = min(len(pos_a[agent]), len(pos_b[agent]))
        max_delta = 0.0
        divergence = None
        for index in range(limit):
            delta = math.dist(pos_a[agent][index], pos_b[agent][index])
            max_delta = max(max_delta, delta)
            if divergence is None and delta > 0.05:
                divergence = index + 1
        per_agent_delta[agent] = {
            "max_position_delta_m": max_delta,
            "first_divergence_step_gt_5cm": divergence,
            "compared_steps": limit,
        }
        if divergence is not None:
            first_divergence = divergence if first_divergence is None else min(first_divergence, divergence)

    seq_a = _pool_sequences(first["decisions"])
    seq_b = _pool_sequences(second["decisions"])
    pool_compare = {}
    for agent in sorted(seq_a):
        if agent not in seq_b:
            continue
        limit = min(len(seq_a[agent]), len(seq_b[agent]))
        equal = sum(1 for i in range(limit) if seq_a[agent][i] == seq_b[agent][i])
        pool_compare[agent] = {
            "compared_decisions": limit,
            "equal_fraction": equal / limit if limit else None,
        }

    return {
        "initial_cav_max_delta_m": cav_delta,
        "initial_background_max_delta_m": bg_initial_max,
        "initial_background_count": [len(bg_a), len(bg_b)],
        "trajectory": per_agent_delta,
        "first_divergence_step_gt_5cm": first_divergence,
        "pool_sequences": pool_compare,
        "trajectory_identical": all(
            value["max_position_delta_m"] == 0.0 for value in per_agent_delta.values()
        ) if per_agent_delta else None,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[9101, 9102, 9103])
    parser.add_argument("--densities", type=int, nargs="+", default=[0, 5, 10, 20])
    parser.add_argument("--steps", type=int, default=common.MAX_STEPS)
    parser.add_argument("--repro-density", type=int, default=10)
    parser.add_argument("--repro-seed", type=int, default=9101)
    parser.add_argument("--out", default=str(common.OUT_ROOT / "p1_2_density"))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    common.ensure_town(common.TOWN)
    metadata = common.base_metadata("P1.2 background-traffic prototype")
    metadata["carla"] = common.ensure_town(common.TOWN)
    metadata.update(
        {
            "seeds": args.seeds,
            "densities": args.densities,
            "repeats_per_density": len(args.seeds),
            "repro_density": args.repro_density,
            "repro_seed": args.repro_seed,
            "tm_port": 18000,
            "background_control": "CARLA Traffic Manager autopilot",
            "spawn_initial_velocity_mps": 0.0,
            "spawn_band_note": "points ordered by distance to the CAV cluster; <=80 m",
        }
    )
    common.atomic_json(out / "metadata.json", metadata)

    common.ensure_town(common.TOWN)
    all_runs: list[dict] = []
    summary_rows: list[dict] = []
    repro_pair: dict | None = None
    for density in args.densities:
        env = common.make_env(args.seeds[0], max_steps=args.steps)
        cleanup = None
        try:
            for seed in args.seeds:
                print(f"[P1.2] density={density} seed={seed}", flush=True)
                episode, decisions, positions = run_episode(
                    env, seed, density, args.steps, trace_background=(density == args.repro_density)
                )
                run = {"episode": episode, "decisions": decisions, "positions": positions}
                all_runs.append(run)
                common.atomic_json(
                    out / f"density{density}_seed{seed}_episode.json", episode
                )
                common.write_csv(
                    out / f"density{density}_seed{seed}_decisions.csv",
                    decisions,
                    fieldnames=[
                        "step", "agent_id", "active", "pool_size", "selected_count",
                        "other_cavs_visible", "background_candidates", "size_cap", "action",
                    ],
                )
                common.write_csv(
                    out / f"density{density}_seed{seed}_positions.csv",
                    positions,
                    fieldnames=[
                        "step", "kind", "agent_id", "actor_id", "x", "y", "speed_mps",
                    ],
                )
                summary_rows.append(
                    {
                        "density": density,
                        "seed": seed,
                        "steps": episode["steps"],
                        "decisions_per_second": episode["decisions_per_second"],
                        "step_wall_seconds": episode["step_wall_seconds"],
                        "episode_wall_seconds": episode["episode_wall_seconds"],
                        "reset_seconds": episode["reset_seconds"],
                        "spawn_seconds": episode["spawn_seconds"],
                        "requested": episode["spawn"]["requested"],
                        "spawned": episode["spawn"]["spawned"],
                        "spawn_failures": episode["spawn"]["spawn_failures"],
                        "pool_3_plus_pct": episode["pool"].get("pool_3_plus_pct"),
                        "all_three_cavs_pct": episode["pool"].get("all_three_cavs_pct"),
                        "with_background_candidate_pct": episode["pool"].get(
                            "with_background_candidate_pct"
                        ),
                        "max_pool": episode["pool"].get("max_pool"),
                        "cav_collisions_background": episode["cav_collisions"]["background"],
                        "background_collisions_total": sum(episode["background_collisions"].values()),
                        "exit_reason": episode["exit_reason"],
                        "traffic_cleanup_ok": episode["traffic_cleanup"]["cleanup_ok"],
                        "remaining_actors": len(episode["traffic_cleanup"]["remaining_actor_ids"]),
                    }
                )
                print(
                    f"[P1.2]   steps={episode['steps']} "
                    f"dps={episode['decisions_per_second']:.2f} "
                    f"pool3+={episode['pool'].get('pool_3_plus_pct', 0):.1f}% "
                    f"bg_coll={sum(episode['background_collisions'].values())} "
                    f"cleanup={episode['traffic_cleanup']['cleanup_ok']}",
                    flush=True,
                )

            if density == args.repro_density:
                print(f"[P1.2] reproducibility rerun density={density} seed={args.repro_seed}", flush=True)
                episode, decisions, positions = run_episode(
                    env, args.repro_seed, density, args.steps, trace_background=True
                )
                second = {"episode": episode, "decisions": decisions, "positions": positions}
                first = next(
                    run for run in all_runs
                    if run["episode"]["density"] == args.repro_density
                    and run["episode"]["seed"] == args.repro_seed
                )
                repro_pair = {
                    "density": density,
                    "seed": args.repro_seed,
                    "comparison": _compare_runs(first, second),
                    "first_episode": first["episode"],
                    "second_episode": episode,
                }
                common.atomic_json(out / "reproducibility.json", repro_pair)
        finally:
            cleanup = env.close()
            common.atomic_json(out / f"cleanup_density{density}.json", cleanup)
        print(f"[P1.2] density={density} env cleanup: {cleanup.get('cleanup_status')}", flush=True)

    common.write_csv(out / "episodes.csv", summary_rows)

    density_table = []
    for density in args.densities:
        rows = [row for row in summary_rows if row["density"] == density]
        dps = [row["decisions_per_second"] for row in rows]
        wall = [row["episode_wall_seconds"] for row in rows]
        pool3 = [row["pool_3_plus_pct"] for row in rows]
        cav_bg = [row["cav_collisions_background"] for row in rows]
        density_table.append(
            {
                "density": density,
                "runs": len(rows),
                "decisions_per_second_mean": statistics.fmean(dps),
                "decisions_per_second_stdev": statistics.pstdev(dps) if len(dps) > 1 else 0.0,
                "episode_wall_seconds_mean": statistics.fmean(wall),
                "reset_seconds_mean": statistics.fmean([row["reset_seconds"] for row in rows]),
                "spawn_seconds_mean": statistics.fmean([row["spawn_seconds"] for row in rows]),
                "requested_total": sum(row["requested"] for row in rows),
                "spawned_total": sum(row["spawned"] for row in rows),
                "spawn_failures_total": sum(row["spawn_failures"] for row in rows),
                "pool_3_plus_pct_mean": statistics.fmean(pool3),
                "all_three_cavs_pct_mean": statistics.fmean(
                    [row["all_three_cavs_pct"] for row in rows]
                ),
                "with_background_candidate_pct_mean": statistics.fmean(
                    [row["with_background_candidate_pct"] for row in rows]
                ),
                "max_pool_max": max(row["max_pool"] for row in rows),
                "cav_background_collisions_total": sum(cav_bg),
                "background_collisions_total": sum(
                    row["background_collisions_total"] for row in rows
                ),
                "cleanup_ok_all": all(row["traffic_cleanup_ok"] for row in rows),
            }
        )
    common.write_csv(out / "density_summary.csv", density_table)
    summary = {
        "metadata": metadata,
        "density_table": density_table,
        "reproducibility": repro_pair,
        "total_runs": len(all_runs),
    }
    common.atomic_json(out / "summary.json", summary)
    print(json.dumps(density_table, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
