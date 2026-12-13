"""P1.1 - Town03 baseline runtime, 4 CAVs, zero background traffic.

Measures the existing environment with the study settings and the existing
observation heuristic. This is an environment-runtime measurement, not a
policy-performance measurement.

Run (CARLA already running):
    python research/phase1_carla/run_baseline.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common


def run_episode(env, seed: int, steps: int) -> tuple[dict, list[dict]]:
    controller = common.episode_controller()
    reset_started = time.perf_counter()
    obs, reset_info = env.reset(seed=seed, selection_seed=seed, v2x_seed=seed)
    reset_seconds = time.perf_counter() - reset_started

    cav_ids = {agent: int(vehicle.id) for agent, vehicle in env.vehicles.items()}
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

    step_seconds: list[float] = []
    controller_seconds: list[float] = []
    decision_rows: list[dict] = []
    trace_rows: list[dict] = []
    last_info: dict | None = None
    actions_by_agent: dict[str, int] = {}
    terminated: dict = {agent: False for agent in env.agents}
    truncated: dict = {agent: False for agent in env.agents}
    steps_done = 0

    for step_index in range(1, int(steps) + 1):
        masks = env.action_masks()
        actions = {}
        for agent in env.agents:
            started = time.perf_counter()
            actions[agent] = controller.act(obs[agent], masks[agent])
            controller_seconds.append(time.perf_counter() - started)
        actions_by_agent = actions

        step_started = time.perf_counter()
        obs, rewards, terminated, truncated, info = env.step(actions)
        step_seconds.append(time.perf_counter() - step_started)
        last_info = info
        steps_done = step_index

        for row in common.collect_decision(info, cav_ids, set(), step_index):
            row["action"] = actions.get(row["agent_id"])
            decision_rows.append(row)
        for agent, vehicle in env.vehicles.items():
            transform = vehicle.get_transform()
            velocity = vehicle.get_velocity()
            trace_rows.append(
                {
                    "step": step_index,
                    "agent_id": agent,
                    "x": float(transform.location.x),
                    "y": float(transform.location.y),
                    "speed_mps": float(velocity.length()),
                    "action": actions.get(agent),
                }
            )

        if all(terminated.values()) or any(truncated.values()):
            break

    wall_seconds = sum(step_seconds)
    pool_rows = [row for row in decision_rows if row.get("active")]
    collision_events = {
        agent: list(env.monitor.collision_events.get(agent, []))
        for agent in env.agents
    } if env.monitor is not None else {}
    episode = {
        "seed": seed,
        "steps": steps_done,
        "sim_seconds": steps_done * common.DECISION_DT,
        "sim_ticks": steps_done * common.TICKS_PER_STEP,
        "reset_seconds": reset_seconds,
        "step_wall_seconds": wall_seconds,
        "episode_wall_seconds": wall_seconds + reset_seconds,
        "decisions_per_second": steps_done / wall_seconds if wall_seconds > 0 else None,
        "sim_seconds_per_wall_second": (steps_done * common.DECISION_DT) / wall_seconds
        if wall_seconds > 0
        else None,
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
        "per_agent_collision": {
            agent: details.get("collision")
            for agent, details in (last_info or {}).get("per_agent", {}).items()
        },
        "collision_events": collision_events,
        "pool": common.summarise_pools(pool_rows),
        "initial_cavs": initial_cavs,
        "reset_selection_seed": reset_info.get("selection_seed"),
        "reset_v2x_seed": reset_info.get("v2x_seed"),
        "route_applied": reset_info.get("route_applied"),
        "actions_tail": actions_by_agent,
    }
    return episode, trace_rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[9101, 9102, 9103, 9104, 9105])
    parser.add_argument("--steps", type=int, default=common.MAX_STEPS)
    parser.add_argument("--out", default=str(common.OUT_ROOT / "p1_1_baseline"))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    common.ensure_town(common.TOWN)
    metadata = common.base_metadata("P1.1 baseline runtime")
    metadata["carla"] = common.ensure_town(common.TOWN)
    metadata["seeds"] = args.seeds
    metadata["repeats"] = len(args.seeds)
    metadata["background_density"] = 0
    common.atomic_json(out / "metadata.json", metadata)

    episodes: list[dict] = []
    env = None
    cleanup_report = None
    try:
        env = common.make_env(args.seeds[0], max_steps=args.steps)
        for seed in args.seeds:
            print(f"[P1.1] seed={seed}", flush=True)
            episode, trace = run_episode(env, seed, args.steps)
            episodes.append(episode)
            common.atomic_json(out / f"episode_seed{seed}.json", episode)
            common.write_csv(
                out / f"trace_seed{seed}.csv",
                trace,
                fieldnames=["step", "agent_id", "x", "y", "speed_mps", "action"],
            )
            print(
                f"[P1.1]   steps={episode['steps']} dps={episode['decisions_per_second']:.2f} "
                f"wall={episode['episode_wall_seconds']:.2f}s reason={episode['ending_reason']}",
                flush=True,
            )
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            cleanup_report = env.close()

    summary_rows = [
        {
            "seed": episode["seed"],
            "steps": episode["steps"],
            "sim_seconds": episode["sim_seconds"],
            "reset_seconds": episode["reset_seconds"],
            "wall_seconds": episode["step_wall_seconds"],
            "episode_wall_seconds": episode["episode_wall_seconds"],
            "decisions_per_second": episode["decisions_per_second"],
            "mean_step_ms": episode["step_timing"]["mean_ms"],
            "p95_step_ms": episode["step_timing"]["p95_ms"],
            "exit_reason": episode["exit_reason"],
            "pool_3_plus_pct": episode["pool"].get("pool_3_plus_pct"),
            "collision_any": episode["collision_any"],
        }
        for episode in episodes
    ]
    common.write_csv(out / "episodes.csv", summary_rows)

    dps = [row["decisions_per_second"] for row in summary_rows]
    wall = [row["episode_wall_seconds"] for row in summary_rows]
    reset = [row["reset_seconds"] for row in summary_rows]
    aggregate = {
        "runs": len(episodes),
        "decisions_per_second": {
            "mean": statistics.fmean(dps),
            "stdev": statistics.pstdev(dps) if len(dps) > 1 else 0.0,
            "min": min(dps),
            "max": max(dps),
        },
        "episode_wall_seconds": {
            "mean": statistics.fmean(wall),
            "stdev": statistics.pstdev(wall) if len(wall) > 1 else 0.0,
            "min": min(wall),
            "max": max(wall),
        },
        "reset_seconds": {
            "mean": statistics.fmean(reset),
            "stdev": statistics.pstdev(reset) if len(reset) > 1 else 0.0,
            "min": min(reset),
            "max": max(reset),
        },
        "cleanup": cleanup_report,
        "all_runs_complete": len(episodes) == len(args.seeds),
    }
    common.atomic_json(out / "summary.json", aggregate)
    print(json.dumps(aggregate, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
