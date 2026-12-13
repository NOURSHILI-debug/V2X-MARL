"""P1.3 - CARLA road-awareness feature availability and query cost.

Measures, on the live server, the cost of every waypoint/vehicle query that a
road-aware observation would need. Read-only: no observation layout is changed.

Run (CARLA already running):
    python research/phase1_carla/run_road_features.py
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


def bench(name: str, fn, *, repeats: int, warmup: int = 5) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - started) / 1e9)
    return {
        "name": name,
        "n": len(samples),
        "mean_ms": 1000.0 * statistics.fmean(samples),
        "p50_ms": 1000.0 * common.percentile(samples, 0.50),
        "p95_ms": 1000.0 * common.percentile(samples, 0.95),
        "max_ms": 1000.0 * max(samples),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--out", default=str(common.OUT_ROOT / "p1_3_road_features"))
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = common.base_metadata("P1.3 road-feature feasibility")
    metadata["repeats"] = args.repeats
    metadata["note"] = (
        "Query costs include CARLA RPC overhead. Composite rows measure the full "
        "code path needed to obtain the feature."
    )
    common.atomic_json(out / "metadata.json", metadata)

    import carla

    common.ensure_town(common.TOWN)
    metadata["carla"] = common.ensure_town(common.TOWN)
    common.atomic_json(out / "metadata.json", metadata)
    env = None
    rows: list[dict] = []
    try:
        env = common.make_env(9101)
        obs, info = env.reset(seed=9101, selection_seed=9101, v2x_seed=9101)
        vehicle = env.vehicles["cav_0"]
        carla_map = env.world.get_map()
        location = vehicle.get_transform().location
        waypoint = carla_map.get_waypoint(
            location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        transform = vehicle.get_transform()
        lane_yaw_deg = float(waypoint.transform.rotation.yaw)
        right_x = -math.sin(math.radians(lane_yaw_deg))
        right_y = math.cos(math.radians(lane_yaw_deg))

        def heading_error() -> float:
            yaw = math.radians(float(transform.rotation.yaw))
            lane_yaw = math.radians(lane_yaw_deg)
            return math.atan2(math.sin(yaw - lane_yaw), math.cos(yaw - lane_yaw))

        def lateral_offset() -> float:
            lane_center = waypoint.transform.location
            return (
                (location.x - lane_center.x) * right_x
                + (location.y - lane_center.y) * right_y
            )

        def distance_to_next_junction() -> float:
            cursor = waypoint
            travelled = 0.0
            previous = cursor.transform.location
            for _ in range(60):
                if cursor.is_junction:
                    return travelled
                candidates = cursor.next(5.0)
                if not candidates:
                    return float("nan")
                cursor = candidates[0]
                current = cursor.transform.location
                travelled += math.dist(
                    (previous.x, previous.y, previous.z),
                    (current.x, current.y, current.z),
                )
                previous = current
            return float("nan")

        def upcoming_curvature() -> float:
            points = waypoint.next(15.0)
            if len(points) < 3:
                return 0.0
            yaws = [math.radians(float(p.transform.rotation.yaw)) for p in points]
            total = 0.0
            for first, second in zip(yaws, yaws[1:]):
                total += abs(math.atan2(math.sin(second - first), math.cos(second - first)))
            return total

        queries = [
            ("map.get_waypoint(project_to_road=True)", carla_map.get_waypoint,
             lambda: carla_map.get_waypoint(
                 location, project_to_road=True, lane_type=carla.LaneType.Driving)),
            ("waypoint.transform", None, lambda: waypoint.transform),
            ("waypoint.lane_width", None, lambda: waypoint.lane_width),
            ("waypoint.lane_id", None, lambda: waypoint.lane_id),
            ("waypoint.is_junction", None, lambda: waypoint.is_junction),
            ("waypoint.get_junction()", None, lambda: waypoint.get_junction()),
            ("waypoint.get_left_lane()", None, lambda: waypoint.get_left_lane()),
            ("waypoint.get_right_lane()", None, lambda: waypoint.get_right_lane()),
            ("waypoint.next(5.0)", None, lambda: waypoint.next(5.0)),
            ("waypoint.next_until_lane_end(5.0)", None,
             lambda: waypoint.next_until_lane_end(5.0)),
            ("vehicle.get_speed_limit()", None, lambda: vehicle.get_speed_limit()),
            ("vehicle.get_traffic_light_state()", None,
             lambda: vehicle.get_traffic_light_state()),
            ("vehicle.is_at_traffic_light()", None, lambda: vehicle.is_at_traffic_light()),
            ("ego heading_error (pure math)", None, heading_error),
            ("ego lateral_offset (pure math)", None, lateral_offset),
            ("distance_to_next_junction (5 m chain, <=300 m)", None,
             distance_to_next_junction),
            ("upcoming_curvature (next(15 m))", None, upcoming_curvature),
        ]
        for name, _unused, fn in queries:
            rows.append(bench(name, fn, repeats=args.repeats))
            print(f"[P1.3] {name}: {rows[-1]['mean_ms']:.4f} ms", flush=True)

        rows.append(
            bench(
                "env._extract_observation_inputs(cav_0)",
                lambda: env._extract_observation_inputs("cav_0"),
                repeats=args.repeats,
            )
        )
        rows.append(
            bench(
                "env._extract_observation_inputs(all 4 agents)",
                lambda: [env._extract_observation_inputs(agent) for agent in env.agents],
                repeats=max(20, args.repeats // 2),
            )
        )
        rows.append(
            bench(
                "env._get_obs() full step observation (4 agents + V2X)",
                lambda: env._get_obs(advance_v2x=False),
                repeats=max(20, args.repeats // 2),
            )
        )
        for row in rows[-3:]:
            print(f"[P1.3] {row['name']}: {row['mean_ms']:.4f} ms", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            cleanup = env.close()
            common.atomic_json(out / "cleanup.json", cleanup)

    common.write_csv(out / "feature_costs.csv", rows)
    common.atomic_json(out / "feature_costs.json", {"metadata": metadata, "rows": rows})
    print(json.dumps(rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
