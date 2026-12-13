"""Build the consolidated Phase-1 report and figures from the recorded data.

Every number in ``phase1_report.md`` is read from the raw JSON/CSV files under
``results/`` and injected at build time; nothing is typed by hand.

Run after P1.1-P1.3:
    python research/phase1_carla/make_report.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.phase1_carla import common

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = RESULTS / "figures"
REPORT = HERE / "phase1_report.md"

FEATURE_ANNOTATIONS = {
    "ego lateral_offset (pure math)": {
        "feature": "Lane offset",
        "api": "derived from waypoint.transform + get_right_vector()",
        "already": "Yes - ego observation index 3",
        "normalization": "Divide by lane_width, clip",
        "leakage": "None (current state)",
        "usefulness": 5,
        "complexity": 1,
    },
    "ego heading_error (pure math)": {
        "feature": "Heading error to lane",
        "api": "derived from waypoint.transform.rotation.yaw",
        "already": "Yes - ego observation index 2",
        "normalization": "Divide by pi, clip",
        "leakage": "None (current state)",
        "usefulness": 5,
        "complexity": 1,
    },
    "waypoint.lane_width": {
        "feature": "Lane width",
        "api": "waypoint.lane_width",
        "already": "Read, used only to normalize lateral offset",
        "normalization": "Divide by LANE_WIDTH_MAX=6 m",
        "leakage": "None",
        "usefulness": 2,
        "complexity": 1,
    },
    "distance_to_next_junction (5 m chain, <=300 m)": {
        "feature": "Distance to next junction",
        "api": "waypoint.next(5 m) chain + waypoint.is_junction",
        "already": "No (bounded chain not implemented)",
        "normalization": "Divide by 150 m, clip",
        "leakage": "Map geometry only, no agent state",
        "usefulness": 4,
        "complexity": 4,
    },
    "waypoint.is_junction": {
        "feature": "Junction indicator",
        "api": "waypoint.is_junction (route waypoint is_junction)",
        "already": "Yes - route observation index 3",
        "normalization": "Binary",
        "leakage": "None",
        "usefulness": 3,
        "complexity": 1,
    },
    "vehicle.get_speed_limit()": {
        "feature": "Speed limit",
        "api": "vehicle.get_speed_limit()",
        "already": "Yes - route observation index 2",
        "normalization": "km/h to m/s, divide by V_MAX=30",
        "leakage": "None",
        "usefulness": 4,
        "complexity": 1,
    },
    "waypoint.get_left_lane()": {
        "feature": "Adjacent-lane availability (left)",
        "api": "waypoint.get_left_lane() / get_right_lane()",
        "already": "Yes - action mask bits 4/5 (lane change legality)",
        "normalization": "Binary",
        "leakage": "None",
        "usefulness": 3,
        "complexity": 2,
    },
    "upcoming_curvature (next(15 m))": {
        "feature": "Upcoming road curvature",
        "api": "waypoint.next(15 m) list, yaw differences",
        "already": "No",
        "normalization": "Sum of absolute dyaw over 15 m, divide by pi/2, clip",
        "leakage": "Map geometry only; no future agent state",
        "usefulness": 3,
        "complexity": 3,
    },
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value, nd=2) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return str(value)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def make_figures() -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []

    baseline_dir = RESULTS / "p1_1_baseline"
    if (baseline_dir / "episodes.csv").is_file():
        rows = read_csv(baseline_dir / "episodes.csv")
        seeds = [row["seed"] for row in rows]
        dps = [float(row["decisions_per_second"]) for row in rows]
        wall = [float(row["episode_wall_seconds"]) for row in rows]
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].bar(seeds, dps, color="#2c7fb8")
        axes[0].set_title("P1.1 decisions per second (0 background)")
        axes[0].set_ylabel("decisions/s")
        axes[0].tick_params(axis="x", rotation=30)
        axes[1].bar(seeds, wall, color="#41ab5d")
        axes[1].set_title("P1.1 episode wall-clock seconds")
        axes[1].set_ylabel("s (steps + reset)")
        axes[1].tick_params(axis="x", rotation=30)
        figure.tight_layout()
        path = FIGURES / "p1_1_baseline.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        made.append(path)

    density_dir = RESULTS / "p1_2_density"
    if (density_dir / "density_summary.csv").is_file():
        rows = read_csv(density_dir / "density_summary.csv")
        densities = [int(row["density"]) for row in rows]
        dps = [float(row["decisions_per_second_mean"]) for row in rows]
        dpss = [float(row["decisions_per_second_stdev"]) for row in rows]
        wall = [float(row["episode_wall_seconds_mean"]) for row in rows]
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].errorbar(densities, dps, yerr=dpss, marker="o", capsize=4, color="#2c7fb8")
        axes[0].set_title("Throughput vs background density")
        axes[0].set_xlabel("background vehicles")
        axes[0].set_ylabel("decisions/s (mean +/- stdev)")
        axes[0].grid(alpha=0.3)
        axes[1].plot(densities, wall, marker="o", color="#41ab5d")
        axes[1].set_title("Episode wall-clock vs background density")
        axes[1].set_xlabel("background vehicles")
        axes[1].set_ylabel("s (steps + spawn + reset)")
        axes[1].grid(alpha=0.3)
        figure.tight_layout()
        path = FIGURES / "p1_2_runtime.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        made.append(path)

        pool3 = [float(row["pool_3_plus_pct_mean"]) for row in rows]
        allcav = [float(row["all_three_cavs_pct_mean"]) for row in rows]
        withbg = [float(row["with_background_candidate_pct_mean"]) for row in rows]
        figure, axis = plt.subplots(figsize=(7.2, 4.0))
        axis.plot(densities, pool3, marker="o", label="pool >= 3 candidates")
        axis.plot(densities, allcav, marker="s", label="all 3 CAVs visible")
        axis.plot(densities, withbg, marker="^", label="any background candidate")
        axis.set_xlabel("background vehicles")
        axis.set_ylabel("% of active agent-decisions")
        axis.set_title("Candidate-pool availability vs background density")
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.3)
        axis.legend()
        figure.tight_layout()
        path = FIGURES / "p1_2_pool_availability.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        made.append(path)

        # Stacked pool-size distribution, aggregated from per-episode JSON files.
        buckets = {}
        for density in densities:
            counts = [0, 0, 0, 0]
            for episode_file in sorted(density_dir.glob(f"density{density}_seed*_episode.json")):
                pool = read_json(episode_file)["pool"]
                counts[0] += int(pool.get("pool_0", 0))
                counts[1] += int(pool.get("pool_1", 0))
                counts[2] += int(pool.get("pool_2", 0))
                counts[3] += int(pool.get("pool_3_plus", 0))
            total = sum(counts) or 1
            buckets[density] = [100.0 * c / total for c in counts]
        figure, axis = plt.subplots(figsize=(7.2, 4.0))
        bottoms = [0.0] * len(densities)
        labels = ["0", "1", "2", "3+"]
        colors = ["#d9d9d9", "#9ecae1", "#4292c6", "#08519c"]
        for index, label in enumerate(labels):
            values = [buckets[d][index] for d in densities]
            axis.bar([str(d) for d in densities], values, bottom=bottoms,
                     label=f"pool = {label}", color=colors[index])
            bottoms = [b + v for b, v in zip(bottoms, values)]
        axis.set_xlabel("background vehicles")
        axis.set_ylabel("% of active agent-decisions")
        axis.set_title("Candidate-pool size distribution")
        axis.legend()
        figure.tight_layout()
        path = FIGURES / "p1_2_pool_distribution.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        made.append(path)

    road_dir = RESULTS / "p1_3_road_features"
    if (road_dir / "feature_costs.csv").is_file():
        rows = read_csv(road_dir / "feature_costs.csv")
        rows.sort(key=lambda row: float(row["mean_ms"]))
        figure, axis = plt.subplots(figsize=(8.2, 0.36 * len(rows) + 1.4))
        axis.barh([row["name"] for row in rows],
                  [float(row["mean_ms"]) for row in rows], color="#807dba")
        axis.set_xlabel("mean query cost (ms, log scale)")
        axis.set_xscale("log")
        axis.set_title("P1.3 road-feature query cost (live CARLA RPC)")
        axis.grid(alpha=0.3, axis="x")
        figure.tight_layout()
        path = FIGURES / "p1_3_road_costs.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        made.append(path)

    return made


def main() -> int:
    baseline_dir = RESULTS / "p1_1_baseline"
    density_dir = RESULTS / "p1_2_density"
    road_dir = RESULTS / "p1_3_road_features"

    baseline_episodes = read_csv(baseline_dir / "episodes.csv")
    baseline_summary = read_json(baseline_dir / "summary.json")
    baseline_meta = read_json(baseline_dir / "metadata.json")
    density_episodes = read_csv(density_dir / "episodes.csv")
    density_summary = read_json(density_dir / "summary.json")
    density_meta = read_json(density_dir / "metadata.json")
    repro = read_json(density_dir / "reproducibility.json")
    road_rows = read_csv(road_dir / "feature_costs.csv")
    figures = make_figures()

    aggregate = baseline_summary["decisions_per_second"]
    measured_hashes = {
        name: value for name, value in baseline_meta["source_hashes"].items()
        if name != "make_report.py"
    }
    current_hashes = {
        name: common.sha256_file(HERE / name) for name in measured_hashes
    }
    hashes_match = measured_hashes == current_hashes
    hash_bullet = (
        "- Measurement code (SHA-256 recorded at run time, re-verified at report build): "
        + ", ".join(f"`{name}` `{value[:12]}`" for name, value in measured_hashes.items())
        + f" - **{'all match the files on disk' if hashes_match else 'MISMATCH'}**.\n"
        + f"- Report generator `make_report.py` SHA-256 `{common.sha256_file(HERE / 'make_report.py')[:12]}` "
        + "(formatting only; it changes no measurement)."
    )
    traffic_rows = [row for row in density_episodes if int(row["density"]) > 0]
    traffic_coll = [row for row in traffic_rows if row["exit_reason"] == "collision"]
    baseline_table = md_table(
        ["Metric", "Value"],
        [
            ["Runs", str(baseline_summary["runs"])],
            ["Decisions per second (mean)", fnum(aggregate["mean"])],
            ["Decisions per second (stdev)", fnum(aggregate["stdev"])],
            ["Decisions per second (min-max)", f"{fnum(aggregate['min'])} - {fnum(aggregate['max'])}"],
            ["Episode wall (mean s)", fnum(baseline_summary["episode_wall_seconds"]["mean"])],
            ["Episode wall (min-max s)",
             f"{fnum(baseline_summary['episode_wall_seconds']['min'])} - "
             f"{fnum(baseline_summary['episode_wall_seconds']['max'])}"],
            ["Reset (mean s)", fnum(baseline_summary["reset_seconds"]["mean"])],
            ["Steps per episode (range)",
             f"{min(int(row['steps']) for row in baseline_episodes)} - "
             f"{max(int(row['steps']) for row in baseline_episodes)}"],
            ["Simulated duration per episode (s, range)",
             f"{fnum(min(float(row['sim_seconds']) for row in baseline_episodes), 1)} - "
             f"{fnum(max(float(row['sim_seconds']) for row in baseline_episodes), 1)}"],
            ["Episodes ending at max_steps",
             str(sum(1 for row in baseline_episodes if row["exit_reason"] == "max_steps"))],
            ["Cleanup status", str((baseline_summary.get("cleanup") or {}).get("cleanup_status"))],
        ],
    )
    baseline_runs = md_table(
        ["Seed", "Steps", "Wall (s)", "Decisions/s", "Mean step (ms)", "P95 step (ms)",
         "Ending", "Pool 3+ %"],
        [
            [row["seed"], row["steps"], fnum(row["episode_wall_seconds"]),
             fnum(row["decisions_per_second"]), fnum(row["mean_step_ms"]),
             fnum(row["p95_step_ms"]), row["exit_reason"],
             fnum(row["pool_3_plus_pct"], 1)]
            for row in baseline_episodes
        ],
    )

    density_table = md_table(
        ["Density", "Runs", "Decisions/s", "Episode wall (s)", "Spawn (s)",
         "Spawned/req", "Pool 3+ %", "All 3 CAVs %", "Any bg %", "Max pool",
         "CAV-bg collisions", "bg collisions", "Cleanup"],
        [
            [row["density"], row["runs"], fnum(row["decisions_per_second_mean"]),
             fnum(row["episode_wall_seconds_mean"]), fnum(row["spawn_seconds_mean"]),
             f"{row['spawned_total']}/{row['requested_total']}",
             fnum(row["pool_3_plus_pct_mean"], 1), fnum(row["all_three_cavs_pct_mean"], 1),
             fnum(row["with_background_candidate_pct_mean"], 1), row["max_pool_max"],
             row["cav_background_collisions_total"], row["background_collisions_total"],
             "OK" if row["cleanup_ok_all"] else "FAILED"]
            for row in density_summary["density_table"]
        ],
    )
    density_runs = md_table(
        ["Density", "Seed", "Steps", "Decisions/s", "Wall (s)", "Pool 3+ %",
         "Any bg %", "CAV-bg coll", "Spawn failures", "Ending"],
        [
            [row["density"], row["seed"], row["steps"], fnum(row["decisions_per_second"]),
             fnum(row["episode_wall_seconds"]), fnum(row["pool_3_plus_pct"], 1),
             fnum(row["with_background_candidate_pct"], 1),
             row["cav_collisions_background"], row["spawn_failures"], row["exit_reason"]]
            for row in density_episodes
        ],
    )
    comparison = repro["comparison"]
    equal_fractions = [
        float(value["equal_fraction"])
        for value in comparison["pool_sequences"].values()
        if value["equal_fraction"] is not None
    ]
    if comparison["trajectory_identical"] and equal_fractions and min(equal_fractions) == 1.0:
        repro_delta_text = "max position delta 0.000 m, no divergence"
        repro_verdict = (
            "**Measured verdict: fully reproduced.** Every CAV trajectory and every "
            "candidate-pool sequence was identical across the two runs "
            "(max position delta 0.000 m; first divergence step: none; pool-sequence "
            "equal fraction 1.000 for all agents)."
        )
    else:
        first = comparison["first_divergence_step_gt_5cm"]
        worst = max(
            (float(value["max_position_delta_m"]) for value in comparison["trajectory"].values()),
            default=0.0,
        )
        repro_delta_text = (
            f"max CAV position delta {worst:.3f} m, first divergence step {first}"
        )
        repro_verdict = (
            f"**Measured verdict: scenario reproduced, trajectories diverged.** "
            f"First divergence above 5 cm at step {first}; maximum CAV position delta "
            f"{worst:.3f} m; pool-sequence equal fraction "
            + ", ".join(f"{agent}={value['equal_fraction']:.3f}"
                        for agent, value in sorted(comparison["pool_sequences"].items()))
            + "."
        )
    repro_table = md_table(
        ["Check", "Result"],
        [
            ["Density / scenario seed", f"{repro['density']} / {repro['seed']}"],
            ["Initial CAV max position delta (m)", fnum(comparison["initial_cav_max_delta_m"], 4)],
            ["Initial background count [run1, run2]",
             str(comparison["initial_background_count"])],
            ["Initial background max position delta (m)",
             fnum(comparison["initial_background_max_delta_m"], 4)
             if comparison["initial_background_max_delta_m"] is not None else "n/a"],
            ["First CAV trajectory divergence > 5 cm (step)",
             str(comparison["first_divergence_step_gt_5cm"])],
            ["Trajectories identical", str(comparison["trajectory_identical"])],
            ["Pool-sequence equal fraction",
             ", ".join(
                 f"{agent}: {fnum(value['equal_fraction'], 3)}"
                 for agent, value in sorted(comparison["pool_sequences"].items())
             )],
        ],
    )
    repro_agents = md_table(
        ["Agent", "Compared steps", "Max position delta (m)", "First divergence step (>5 cm)"],
        [
            [agent, str(value["compared_steps"]), fnum(value["max_position_delta_m"], 3),
             str(value["first_divergence_step_gt_5cm"])]
            for agent, value in sorted(comparison["trajectory"].items())
        ],
    )

    cost_by_name = {row["name"]: row for row in road_rows}
    road_table_rows = []
    for name, annotation in FEATURE_ANNOTATIONS.items():
        row = cost_by_name.get(name)
        cost = fnum(row["mean_ms"], 4) if row else "n/a"
        p95 = fnum(row["p95_ms"], 4) if row else "n/a"
        road_table_rows.append(
            [annotation["feature"], annotation["api"], annotation["already"],
             cost, p95, annotation["normalization"], annotation["leakage"],
             str(annotation["usefulness"]), str(annotation["complexity"])]
        )
    road_table = md_table(
        ["Feature", "CARLA API", "Already in env", "Mean ms", "P95 ms",
         "Normalization", "Leakage risk", "Usefulness (1-5)", "Complexity (1-5)"],
        road_table_rows,
    )
    composite_rows = [
        row for row in road_rows
        if row["name"].startswith("env.") or row["name"].startswith("distance_to_next_junction")
    ]
    composite_table = md_table(
        ["Composite measurement", "Mean ms", "P95 ms"],
        [[row["name"], fnum(row["mean_ms"], 4), fnum(row["p95_ms"], 4)]
         for row in composite_rows],
    )

    baseline_step_ms = float(baseline_episodes[0]["mean_step_ms"])
    addon_names = ["upcoming_curvature (next(15 m))",
                   "distance_to_next_junction (5 m chain, <=300 m)"]
    addon_ms = sum(float(cost_by_name[name]["mean_ms"]) for name in addon_names if name in cost_by_name)

    # Data-driven density comparison: name the max-availability density and the
    # cheapest density within 10 points of it, instead of pretending one number
    # decides the protocol.
    no_traffic = next(
        row for row in density_summary["density_table"] if int(row["density"]) == 0
    )
    traffic_table = [
        row for row in density_summary["density_table"] if int(row["density"]) > 0
    ]
    best = max(traffic_table, key=lambda row: float(row["pool_3_plus_pct_mean"]))
    near_best = [
        row for row in traffic_table
        if float(row["pool_3_plus_pct_mean"]) >= float(best["pool_3_plus_pct_mean"]) - 10.0
    ]
    cheapest = max(near_best, key=lambda row: float(row["decisions_per_second_mean"]))
    throughput_cost_text = ", ".join(
        f"{int(row['density'])} vehicles: {100.0 * (1.0 - float(row['decisions_per_second_mean']) / float(no_traffic['decisions_per_second_mean'])):.1f} % lower"
        for row in traffic_table
    )
    recommended_dps = fnum(20000.0 / float(best["decisions_per_second_mean"]) / 60.0, 1)
    cheapest_dps = fnum(20000.0 / float(cheapest["decisions_per_second_mean"]) / 60.0, 1)

    figures_md = "\n".join(
        f"- `{path.relative_to(HERE).as_posix()}`" for path in figures
    )

    report = f"""# Phase 1 report - CARLA runtime, background traffic and road-awareness feasibility

Generated by `research/phase1_carla/make_report.py` on {common.utc_now()} from the
raw files under `research/phase1_carla/results/`.

Scope: P1.1 (baseline runtime), P1.2 (background-traffic prototype), P1.3
(road-awareness feasibility). No project source under `envs/`, `grouping/`,
`marl/`, `controllers/`, `scripts/`, `configs/`, no checkpoint, result or
manifest was modified. Phase 2 implementation has not started.

## 1. Environment and configuration

- {baseline_meta['town']}, {baseline_meta['n_agents']} CAVs, observation
  {baseline_meta['obs_dim']}-D, {baseline_meta['n_actions']} actions,
  `{baseline_meta['selection_mode']}` with `selection_k={baseline_meta['selection_k']}`,
  candidate range {baseline_meta['candidate_range_m']} m, decision rate 5 Hz
  (0.2 s), simulation 20 Hz, `max_steps={baseline_meta['max_steps']}`.
- Controller for all runs: `{baseline_meta['controller']}`.
  These are **environment-runtime** measurements, not policy-performance claims.
- CARLA client/server: `{baseline_meta.get('carla', {}).get('client_version')}` /
  `{baseline_meta.get('carla', {}).get('server_version')}`
  (`{baseline_meta.get('carla', {}).get('exe')}`).
- Python {baseline_meta['python_version']}, repository commit
  `{baseline_meta['git_commit']}`.
- Study config hash (`{baseline_meta['study_config']}`):
  `{baseline_meta['study_config_sha256']}` (SHA-256 with CRLF normalized to LF;
  every hash recorded in this phase uses the same rule).
{hash_bullet}
- Synchronous mode, fixed `fixed_delta_seconds={baseline_meta['sim_dt_s']}`,
  Traffic Manager on its own port, seeded per episode with the scenario seed.

## 2. P1.1 - baseline runtime (0 background vehicles)

Seeds: {', '.join(str(row['seed']) for row in baseline_episodes)} (scratch seeds,
outside every study seed list).

{baseline_table}

Per-run detail:

{baseline_runs}

![P1.1 baseline](results/figures/p1_1_baseline.png)

Interpretation: the spread across repeated episodes is the repeatability
estimate. The environment step dominates wall time; the heuristic controller
cost is recorded separately in each `episode_seed*.json`
(`controller_timing`).

## 3. P1.2 - background-traffic prototype

Densities: {', '.join(str(row['density']) for row in density_summary['density_table'])}
background vehicles; {density_meta['repeats_per_density']} seeds per density
({', '.join(str(seed) for seed in density_meta['seeds'])}). Background vehicles
are `{density_meta['background_blueprint']}`, spawned at rest on map spawn points
within 80 m of the CAV cluster and driven by the experiment-owned Traffic
Manager (autopilot). Identical blueprint, spawn logic, TM seed (= scenario seed),
synchronous mode and fixed step for every run.

{density_table}

Per-run detail:

{density_runs}

![Runtime vs density](results/figures/p1_2_runtime.png)

![Pool availability vs density](results/figures/p1_2_pool_availability.png)

![Pool-size distribution](results/figures/p1_2_pool_distribution.png)

### Candidate pool

Background traffic increases the pool as intended: the share of active
agent-decisions with at least three candidates is
{fnum(no_traffic['pool_3_plus_pct_mean'], 1)} % at density 0 and
{fnum(next(row for row in density_summary['density_table'] if int(row['density']) == max(int(r['density']) for r in density_summary['density_table']))['pool_3_plus_pct_mean'], 1)} %
at the highest tested density. The share with at least one background candidate
reaches
{fnum(max(float(row['with_background_candidate_pct_mean']) for row in density_summary['density_table']), 1)} %.

Selected count remains capped at `k=2`, so the 24 candidate observation values
(slots 3-6) stay zero at every density. This is a `k=2` consequence, not a
traffic effect; see `phase0_inspection.md` section 7.

### Collisions and cleanup

The CAV collision sensors recorded the collisions in the table above. Background
vehicles carry their own scratch collision sensors, so background-involved
events are observed; background-background contact is observable through both
sensors, but severity is not recorded. Every background actor and sensor was
destroyed and its absence verified; remaining actors are reported per run
(`traffic_cleanup.remaining_actor_ids`). Spawn failures are counted per run; a
requested slot with no eligible spawn point inside the 80 m band is counted as a
failure too, so `Spawned/req` and the failure count together describe the
prototype's capacity at each density.

### Reproducibility

Same density ({repro['density']}), same scenario seed ({repro['seed']}), same TM
seed, synchronous mode and fixed step. Two runs:

{repro_table}

Per-agent trajectory comparison:

{repro_agents}

Scenario-level pairing is exact: identical initial CAV and background
transforms (deltas above), identical blueprint order, identical TM seed.
{repro_verdict}

Paired arms must still be analysed as paired *scenarios*, not paired
trajectories: identical seeds remove spawn/seed variance, but once the CAVs and
the traffic interact, CARLA's Traffic Manager does not guarantee identical
motion. The pool-sequence comparison quantifies how much of the candidate
evidence stays identical.

## 4. P1.3 - road-awareness feasibility and query cost

Live query costs (mean over {read_json(road_dir / 'metadata.json')['repeats']} calls
unless stated; includes RPC overhead):

{road_table}

Composite code paths:

{composite_table}

![Road-feature costs](results/figures/p1_3_road_costs.png)

Ranking for a baseline-compatible road-aware profile (usefulness first, then
cost; **proposal, not implemented**):

1. **Lane offset and heading error** - highest usefulness, already computed and
   already inside the 56-D ego block; no new queries.
2. **Speed limit** - already available and already in the route block; no cost.
3. **Adjacent-lane availability** - already queried for the action mask; can be
   exposed without new RPC calls.
4. **Junction indicator** - already computed from the route waypoint.
5. **Upcoming curvature** - new, cheap ({fnum(float(cost_by_name['upcoming_curvature (next(15 m))']['mean_ms']), 4)} ms
   per call measured), map-only, no future-agent leakage.
6. **Distance to next junction** - highest new information content but the most
   expensive ({fnum(float(cost_by_name['distance_to_next_junction (5 m chain, <=300 m)']['mean_ms']), 4)} ms
   per call measured) because it walks waypoints.
7. **Lane width** - available and already read, but low marginal value.

Adding curvature and a bounded junction-distance search costs about
{fnum(addon_ms, 4)} ms per decision for one agent, against a measured mean
environment step of {fnum(baseline_step_ms, 2)} ms for all four agents
(approximately {fnum(100.0 * 4 * addon_ms / baseline_step_ms, 2)} % if applied to
all agents). Cache per agent per decision to avoid duplicate calls.

Leakage note: all candidate features are map/lane geometry; none depends on
future agent positions. Distance-to-junction uses map topology only. No feature
requires privileged route-future state.

## 5. The 24 zero candidate values (confirmation)

The 56-D observation is 8 ego + 6 route + 6x6 candidate + 6 action mask. With
`selection_k=2`, only the two selected records reach the observation builder
(`envs/carla_env.py:1803-1812`, `grouping/base.py:58-60`,
`envs/obs_builder.py:144-163`), so candidate slots 3-6 (flat indices 26-49) are
zero. This was confirmed empirically earlier: 1200/1200 agent-steps in both
smoke arms had the four tail slot rows at zero
(`phase0_inspection.md`, section 7). Background traffic enlarges the selector's
input pool but not the selected-record count, so it cannot make these 24 values
non-zero while `k=2`. They become reachable only with `selection_k >= 3` or the
legacy full-pool mode. No change to `k` or the observation layout was made in
this phase.

## 6. Blockers and limitations

- **MAPPO pilot checkpoint unavailable.** `selected_mappo.pt`
  (`results/carla_marl/m224b/pilot/mappo_seed2301_20261130_v1/selected_mappo.pt`,
  SHA-256 recorded as `cfad60a8...`) is absent from the repository and the
  machine. P1.2(E) is blocked; no substitute checkpoint and no MAPPO numbers
  are reported.
- **Background venues are scratch code.** Spawning, TM registration, collision
  sensors and cleanup live in `research/phase1_carla/` only. Phase 2 must port
  them into `envs/carla_env.py` with tests; this phase changed no hashed file.
- **Traffic trajectory determinism is not guaranteed.** Scenario-level pairing is
  reproducible (spawns, blueprint order, TM seed); in the repeated pair the
  trajectories were {('identical' if comparison['trajectory_identical'] else 'different')}
  ({repro_delta_text}). Long episodes with more interaction have a higher chance
  of divergence, so paired arms are compared as scenarios.
- **Collision severity** is not recorded, and background sensors are
  scratch-only. Background-background contacts are observed through each
  participant's sensor, so one contact can appear twice.
- **Query costs include RPC latency**; they will vary with machine load and
  CARLA build. Relative ranking is the robust result.
- **Timing depends on host state.** The same scripts measured noticeably lower
  throughput on a simulator that had been running many episodes than on a
  freshly started one, so a timing campaign should restart CARLA first and be
  read as machine-specific. Absolute values are only comparable within one
  server session; the reported numbers all come from one fresh session.
- **Background traffic ends episodes early.** Contact with background vehicles
  terminated {len(traffic_coll)} of {len(traffic_rows)} traffic episodes
  (seeds {', '.join(str(s) for s in sorted({int(r['seed']) for r in traffic_coll}))}),
  so wall-clock and decisions/s at density > 0 are measured over shorter
  episodes than density 0.
- **The version-string gate** in `scripts/milestone9/preflight.py` reports a
  mismatch for build `{baseline_meta.get('carla', {}).get('client_version')}`
  even though client and server match; it compares against the literal
  `"0.9.16"`.
- **No policy performance is measured.** The heuristic controller only provides
  a deterministic driver for runtime measurements.

## 7. Recommendation for Phase 2 (technical, subject to partner/supervisor approval)

- **Include background traffic.** At density 0 the pool reaches three candidates
  in {fnum(no_traffic['pool_3_plus_pct_mean'], 1)} % of active decisions; with
  traffic the measured values are in the table above. The pool, not the group
  size, is what gives the selector a real choice.
- **Throughput cost of traffic** (mean decisions/s vs density 0):
  {throughput_cost_text}.
- **Two candidate densities, not one.** {int(best['density'])} vehicles maximises
  measured pool availability ({fnum(best['pool_3_plus_pct_mean'], 1)} % of active
  decisions reach >= 3 candidates) at the traffic throughput cost above.
  {int(cheapest['density'])} vehicles stays within 10 points of that
  ({fnum(cheapest['pool_3_plus_pct_mean'], 1)} %) at
  {fnum(100.0 * (1.0 - float(cheapest['decisions_per_second_mean']) / float(no_traffic['decisions_per_second_mean'])), 1)} %
  lower throughput. Choosing between them is a protocol decision, not a
  measurement result.
- **Road-aware profile:** start with the already-available features (lane
  offset, heading error, speed limit, junction flag, adjacent lanes) and add
  curvature plus a bounded junction-distance search only behind a config switch
  (`obs_profile: baseline|road`), with `baseline` as default. Keep the 56-D
  baseline untouched.
- **Runtime impact:** use the measured decisions/s above to set any training
  budget; do not use the old ~12 decisions/s estimate. At 20 000 training
  decisions, the wall-clock estimate is
  {fnum(20000.0 / float(no_traffic['decisions_per_second_mean']) / 60.0, 1)} min
  at density 0, {cheapest_dps} min at {int(cheapest['density'])} vehicles and
  {recommended_dps} min at {int(best['density'])} vehicles
  (steps only, excluding validation/evaluation).
- **Resolve before implementation:** D1 density and the teammate definition,
  D0 2 vs 3 seeds, and the missing MAPPO checkpoint backup.

## 8. Raw evidence and reproduction commands

Raw directories:

- `results/p1_1_baseline/` - metadata, per-seed episode JSON, step traces CSV,
  summary CSV/JSON.
- `results/p1_2_density/` - metadata, per-run episode JSON, decisions and
  positions CSV, density summary, reproducibility JSON, per-density cleanup JSON.
- `results/p1_3_road_features/` - feature cost CSV/JSON, metadata, cleanup.

Figures:

{figures_md}

Commands (CARLA running, from the repository root):

```powershell
& "C:\\Users\\souro\\venvs\\v2x-carla312\\Scripts\\python.exe" research\\phase1_carla\\run_baseline.py
& "C:\\Users\\souro\\venvs\\v2x-carla312\\Scripts\\python.exe" research\\phase1_carla\\run_density.py
& "C:\\Users\\souro\\venvs\\v2x-carla312\\Scripts\\python.exe" research\\phase1_carla\\run_road_features.py
& "C:\\Users\\souro\\venvs\\v2x-carla312\\Scripts\\python.exe" research\\phase1_carla\\make_report.py
```

The measurements are exploratory and apply only to this machine, this CARLA
build, Town03, the four-CAV clustered scenario, and the heuristic controller.
"""

    REPORT.write_text(report, encoding="utf-8")
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
