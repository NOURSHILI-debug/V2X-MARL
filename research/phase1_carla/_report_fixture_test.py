"""Offline smoke test of make_report.py using synthetic fixture data.

Writes fixtures into a temp directory, points make_report at them, and checks
the Markdown report and figures are produced. Deleted by the caller.
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

TMP = Path(tempfile.mkdtemp(prefix="p1_report_"))
RESULTS = TMP / "results"


def wjson(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def wcsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


base_meta = {
    "town": "Town03",
    "n_agents": 4,
    "obs_dim": 56,
    "n_actions": 6,
    "selection_mode": "nearest_k",
    "selection_k": 2,
    "candidate_range_m": 50.0,
    "max_steps": 300,
    "controller": "controllers.observation_heuristic.ObservationHeuristicController",
    "python_version": "3.12.10",
    "git_commit": "deadbeef",
    "study_config": "configs/m224b_main_mappo.json",
    "study_config_sha256": "abc123",
    "sim_dt_s": 0.05,
    "carla": {
        "client_version": "0.9.16-dev",
        "server_version": "0.9.16-dev",
        "exe": r"C:\Carla\CarlaUE4.exe",
    },
}

wjson(RESULTS / "p1_1_baseline" / "metadata.json", base_meta)
runs = [
    {"seed": 9101 + i, "steps": 300, "sim_seconds": 60.0, "reset_seconds": 2.0 + 0.1 * i,
     "wall_seconds": 25.0 + i, "episode_wall_seconds": 27.0 + i,
     "decisions_per_second": 12.0 - 0.2 * i, "mean_step_ms": 83.0 + i,
     "p95_step_ms": 95.0 + i, "exit_reason": "timeout",
     "pool_3_plus_pct": 30.0 + i, "collision_any": False}
    for i in range(5)
]
wcsv(RESULTS / "p1_1_baseline" / "episodes.csv", runs)
wjson(RESULTS / "p1_1_baseline" / "summary.json", {
    "runs": 5,
    "decisions_per_second": {"mean": 11.6, "stdev": 0.14, "min": 11.2, "max": 12.0},
    "episode_wall_seconds": {"mean": 29.0, "stdev": 0.7, "min": 27.0, "max": 31.0},
    "reset_seconds": {"mean": 2.2, "stdev": 0.1, "min": 2.0, "max": 2.4},
    "cleanup": {"cleanup_status": "success"},
    "all_runs_complete": True,
})

wjson(RESULTS / "p1_2_density" / "metadata.json", {**base_meta, "seeds": [9101, 9102, 9103],
                                                  "repeats_per_density": 3,
                                                  "background_blueprint": "vehicle.audi.a2"})
density_rows = []
density_episodes = []
for density, base_dps, pool3 in [(0, 11.5, 25.0), (5, 10.8, 55.0), (10, 9.9, 78.0), (20, 7.5, 90.0)]:
    for i, seed in enumerate([9101, 9102, 9103]):
        density_episodes.append({
            "density": density, "seed": seed, "steps": 300,
            "decisions_per_second": base_dps - 0.1 * i,
            "step_wall_seconds": 25.0, "episode_wall_seconds": 28.0,
            "reset_seconds": 2.0, "spawn_seconds": 0.4,
            "requested": density, "spawned": density, "spawn_failures": 0,
            "pool_3_plus_pct": pool3 - i, "all_three_cavs_pct": 40.0,
            "with_background_candidate_pct": 60.0 if density else 0.0,
            "max_pool": 3 + i,
            "cav_collisions_background": 1 if density == 20 else 0,
            "background_collisions_total": density // 5,
            "exit_reason": "timeout",
            "traffic_cleanup_ok": True, "remaining_actors": 0,
        })
        wjson(RESULTS / "p1_2_density" / f"density{density}_seed{seed}_episode.json",
              {"pool": {"pool_0": 10, "pool_1": 40, "pool_2": 200, "pool_3_plus": int(pool3 * 3)}})
    density_rows.append({
        "density": density, "runs": 3, "decisions_per_second_mean": base_dps,
        "decisions_per_second_stdev": 0.1, "episode_wall_seconds_mean": 28.0,
        "reset_seconds_mean": 2.0, "spawn_seconds_mean": 0.4,
        "requested_total": density * 3, "spawned_total": density * 3, "spawn_failures_total": 0,
        "pool_3_plus_pct_mean": pool3, "all_three_cavs_pct_mean": 40.0,
        "with_background_candidate_pct_mean": 60.0 if density else 0.0,
        "max_pool_max": 5, "cav_background_collisions_total": 0,
        "background_collisions_total": density // 5, "cleanup_ok_all": True,
    })
wcsv(RESULTS / "p1_2_density" / "episodes.csv", density_episodes)
wcsv(RESULTS / "p1_2_density" / "density_summary.csv", density_rows)
wjson(RESULTS / "p1_2_density" / "summary.json", {"density_table": density_rows})
wjson(RESULTS / "p1_2_density" / "reproducibility.json", {
    "density": 10, "seed": 9101,
    "comparison": {
        "initial_cav_max_delta_m": 0.0,
        "initial_background_count": [10, 10],
        "initial_background_max_delta_m": 0.0,
        "first_divergence_step_gt_5cm": 17,
        "trajectory_identical": False,
        "trajectory": {f"cav_{i}": {"compared_steps": 300, "max_position_delta_m": 3.2 + i,
                                    "first_divergence_step_gt_5cm": 17 + i} for i in range(4)},
        "pool_sequences": {f"cav_{i}": {"compared_decisions": 300, "equal_fraction": 0.9} for i in range(4)},
    },
    "first_episode": {}, "second_episode": {},
})

wjson(RESULTS / "p1_3_road_features" / "metadata.json", {**base_meta, "repeats": 200})
feature_rows = [
    {"name": "ego lateral_offset (pure math)", "n": 200, "mean_ms": 0.002, "p50_ms": 0.002, "p95_ms": 0.003, "max_ms": 0.01},
    {"name": "ego heading_error (pure math)", "n": 200, "mean_ms": 0.002, "p50_ms": 0.002, "p95_ms": 0.003, "max_ms": 0.01},
    {"name": "waypoint.lane_width", "n": 200, "mean_ms": 0.001, "p50_ms": 0.001, "p95_ms": 0.002, "max_ms": 0.01},
    {"name": "waypoint.is_junction", "n": 200, "mean_ms": 0.001, "p50_ms": 0.001, "p95_ms": 0.002, "max_ms": 0.01},
    {"name": "waypoint.get_left_lane()", "n": 200, "mean_ms": 0.05, "p50_ms": 0.05, "p95_ms": 0.07, "max_ms": 0.1},
    {"name": "vehicle.get_speed_limit()", "n": 200, "mean_ms": 0.04, "p50_ms": 0.04, "p95_ms": 0.06, "max_ms": 0.1},
    {"name": "upcoming_curvature (next(15 m))", "n": 200, "mean_ms": 0.30, "p50_ms": 0.29, "p95_ms": 0.4, "max_ms": 0.5},
    {"name": "distance_to_next_junction (5 m chain, <=300 m)", "n": 200, "mean_ms": 2.5, "p50_ms": 2.4, "p95_ms": 3.0, "max_ms": 4.0},
    {"name": "env._get_obs() full step observation (4 agents + V2X)", "n": 100, "mean_ms": 1.2, "p50_ms": 1.1, "p95_ms": 1.5, "max_ms": 2.0},
    {"name": "env._extract_observation_inputs(cav_0)", "n": 200, "mean_ms": 0.3, "p50_ms": 0.3, "p95_ms": 0.4, "max_ms": 0.6},
    {"name": "env._extract_observation_inputs(all 4 agents)", "n": 100, "mean_ms": 1.1, "p50_ms": 1.0, "p95_ms": 1.4, "max_ms": 1.9},
]
wcsv(RESULTS / "p1_3_road_features" / "feature_costs.csv", feature_rows)

import research.phase1_carla.make_report as mr

mr.HERE = TMP
mr.RESULTS = RESULTS
mr.FIGURES = RESULTS / "figures"
mr.REPORT = TMP / "phase1_report.md"

exit_code = mr.main()
text = mr.REPORT.read_text(encoding="utf-8")
print("report bytes:", len(text))
print("figures:", sorted(p.name for p in mr.FIGURES.glob("*.png")))
for must in ("## 2. P1.1", "## 3. P1.2", "## 4. P1.3", "Reproducibility",
             "Blockers and limitations", "Recommendation for Phase 2",
             "Most practical tested density", "pool >= 3"):
    print(f"contains {must!r}:", must in text)
print("TMP:", TMP)
raise SystemExit(exit_code)
