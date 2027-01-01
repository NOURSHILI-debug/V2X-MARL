"""Generate reproducible figures and result indexes from CARLA MARL artifacts.

JSON/CSV remain authoritative; figures are derived only from those files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ALGORITHM_ORDER = ("VDN", "QMIX", "MAPPO")
ALGORITHM_COLORS = {"VDN": "#3973ac", "QMIX": "#e07a21", "MAPPO": "#3b8f5a"}
FIGURE_DESCRIPTIONS = {
    "figure1_training_learning_curve": "Raw training episode returns and rolling mean across training seeds.",
    "figure2_validation_performance": "Selected checkpoint validation route progress (primary), team success (secondary), and share of agents that reached their goal, averaged over every training seed's selected checkpoint.",
    "figure3_safety_reliability": "Town03 evaluation collision/timeout rates among completed episodes plus valid and excluded counts.",
    "figure4_realized_group_size": "Agent-decision group-size proportions for selected_count 0, 1, and 2 and candidate-pool availability.",
    "figure5_episode_outcomes": "Town03 evaluation outcomes from recorded terminal fields, including excluded episodes.",
}


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _num(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in ("True", "true", "1", 1):
        return True
    if value in ("False", "false", "0", 0):
        return False
    return None


def _load_run(root: str | Path) -> dict[str, Any]:
    path = Path(root).resolve()
    provenance = _json(path / "provenance.json")
    config = _json(path / "config.json") or provenance.get("config", {})
    algorithm = str(config.get("algorithm", provenance.get("algorithm", path.name))).upper()
    return {
        "root": path,
        "experiment_id": provenance.get("experiment_id", path.name),
        "algorithm": algorithm,
        "config": config,
        "provenance": provenance,
        "training": _rows(path / "training_metrics.csv"),
        "validation": _rows(path / "validation_metrics.csv"),
        "evaluation": _rows(path / "town03_evaluation.csv"),
    }


def _rolling(values: np.ndarray, window: int = 3) -> np.ndarray:
    if not len(values):
        return values
    width = min(max(1, int(window)), len(values))
    return np.convolve(values, np.ones(width, dtype=float) / width, mode="valid")


def _save_figure(fig: plt.Figure, directory: Path, stem: str) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    png = directory / f"{stem}.png"
    pdf = directory / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [str(png), str(pdf)]


def _metric(values: list[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _count(value: Any) -> int:
    number = _num(value)
    return max(0, int(number)) if math.isfinite(number) else 0


def _evaluation_by_training_seed(run: dict[str, Any]) -> dict[str, Any]:
    """Summarize each independently trained policy, so variation is visible."""
    seeds = sorted({row.get("checkpoint_training_seed") or "unknown" for row in run["evaluation"]})
    return {
        seed: _evaluation_summary({**run, "evaluation": [
            row for row in run["evaluation"]
            if (row.get("checkpoint_training_seed") or "unknown") == seed]})
        for seed in seeds
    }


def _evaluation_summary(run: dict[str, Any]) -> dict[str, Any]:
    rows = run["evaluation"]
    complete = [row for row in rows if row.get("status") == "complete"]
    excluded = [row for row in rows if row.get("status") != "complete"]
    valid_denominator = len(complete)
    success = [_bool(row.get("team_success")) for row in complete]
    collision = [_bool(row.get("collision")) for row in complete]
    timeout = [_bool(row.get("timeout")) for row in complete]
    route = [_num(row.get("route_completion_fraction")) for row in complete]
    progress = [_num(row.get("route_progress")) for row in complete]
    returns = [_num(row.get("team_reward_total")) for row in complete]
    decision_count = sum(_count(row.get("candidate_decisions")) for row in complete)
    pool_available = sum(_count(row.get("candidate_pool_available_steps")) for row in complete)
    group_counts = {
        size: sum(_count(row.get(f"group_size_{size}")) for row in complete)
        for size in (0, 1, 2)
    }
    success_values = [float(value) for value in success if value is not None]
    collision_values = [float(value) for value in collision if value is not None]
    timeout_values = [float(value) for value in timeout if value is not None]
    return {
        "attempted_episodes": len(rows),
        "valid_episodes": valid_denominator,
        "failed_or_incomplete_episodes": len(excluded),
        "team_success_rate": _metric(success_values),
        "team_success_denominator": len(success_values),
        # "Route completion" is the historical name for the share of agents
        # that reached their goal. "Route progress" is distance covered.
        "mean_route_completion_fraction": _metric(route),
        "mean_route_progress": _metric(progress),
        "route_progress_denominator": sum(math.isfinite(value) for value in progress),
        "route_completion_denominator": sum(math.isfinite(value) for value in route),
        "collision_rate_among_valid_episodes": _metric(collision_values),
        "collision_rate_denominator": len(collision_values),
        "timeout_rate_among_valid_episodes": _metric(timeout_values),
        "timeout_rate_denominator": len(timeout_values),
        "mean_team_reward_total": _metric(returns),
        "team_reward_denominator": sum(math.isfinite(value) for value in returns),
        "candidate_decisions": decision_count,
        "candidate_pool_available_agent_decisions": pool_available,
        "candidate_pool_availability_rate": (
            pool_available / decision_count if decision_count else None
        ),
        "group_size_agent_decisions": {str(size): count for size, count in group_counts.items()},
        "group_size_proportions": ({str(size): count / sum(group_counts.values())
            for size, count in group_counts.items()} if sum(group_counts.values()) else {}),
        "exclusion_reasons": [row.get("reason", "not_complete") for row in excluded],
    }


def _render_figures(runs: list[dict[str, Any]], figure_dir: Path) -> dict[str, list[str]]:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.titlesize": 14})
    files: dict[str, list[str]] = {}

    # Figure 1: raw returns plus smoothed per-seed curves and across-seed spread.
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for run in runs:
        algorithm = run["algorithm"]
        color = ALGORITHM_COLORS.get(algorithm, "#666666")
        by_seed: dict[str, list[tuple[float, float]]] = {}
        for row in run["training"]:
            x, y = _num(row.get("total_steps")), _num(row.get("team_reward_total"))
            if math.isfinite(x) and math.isfinite(y):
                by_seed.setdefault(row.get("training_seed", "?"), []).append((x, y))
        seed_curves = []
        for seed, pairs in sorted(by_seed.items()):
            pairs.sort()
            x = np.asarray([point[0] for point in pairs], dtype=float)
            y = np.asarray([point[1] for point in pairs], dtype=float)
            ax.plot(x, y, marker="o", markersize=2.5, linewidth=0.8,
                    alpha=0.3, color=color, label=f"{algorithm} seed {seed} raw")
            smoothed = _rolling(y, 3)
            sx = x[len(x) - len(smoothed):]
            ax.plot(sx, smoothed, linewidth=1.4, alpha=0.65, color=color)
            if len(sx):
                seed_curves.append((sx, smoothed))
        if len(seed_curves) >= 2:
            low = max(curve[0][0] for curve in seed_curves)
            high = min(curve[0][-1] for curve in seed_curves)
            if high >= low:
                grid = np.linspace(low, high, 50)
                aligned = np.vstack([np.interp(grid, x, y) for x, y in seed_curves])
                mean = aligned.mean(axis=0)
                spread = aligned.std(axis=0, ddof=0)
                ax.plot(grid, mean, color=color, linewidth=2.6, label=f"{algorithm} seed mean")
                ax.fill_between(grid, mean - spread, mean + spread, color=color, alpha=0.16)
        elif seed_curves:
            x, y = seed_curves[0]
            ax.plot(x, y, color=color, linewidth=2.6, label=f"{algorithm} rolling mean")
    ax.set_title("Training team return (raw episodes and rolling mean, window=3)")
    ax.set_xlabel("Environment decision steps")
    ax.set_ylabel("Team reward per episode")
    ax.grid(alpha=0.25)
    if ax.lines:
        ax.legend(ncol=2)
    else:
        ax.text(0.5, 0.5, "Training returns not recorded", transform=ax.transAxes, ha="center")
    files["figure1_training_learning_curve"] = _save_figure(fig, figure_dir, "figure1_training_learning_curve")

    # Figure 2: validation metrics have distinct panels/units.
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.4))
    metric_specs = [
        ("route_progress", "Mean route progress (primary)", (0, 1)),
        ("team_success", "Team success rate (secondary)", (0, 1)),
        # This historical column is the share of agents that reached their goal.
        ("route_completion_fraction", "Share of agents at goal", (0, 1)),
    ]
    for ax, (field, title, ylim) in zip(axes, metric_specs):
        means = []
        labels = []
        for run in runs:
            selected = [row for row in run["validation"]
                        if _bool(row.get("selected_checkpoint")) is True and row.get("status") == "complete"]
            values = []
            for row in selected:
                key = field
                value = _bool(row.get(key)) if key == "team_success" else _num(row.get(key))
                if value is not None and (not isinstance(value, float) or math.isfinite(value)):
                    values.append(float(value))
            labels.append(run["algorithm"])
            means.append(_metric(values))
        x = np.arange(len(labels))
        height = [value if value is not None else 0.0 for value in means]
        bars = ax.bar(x, height, color=[ALGORITHM_COLORS.get(a, "#666666") for a in labels])
        for bar, value in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (0.02 if field != "team_reward_total" else 0.01),
                    "n/a" if value is None else f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if ylim:
            ax.set_ylim(*ylim)
    fig.suptitle("Selected-checkpoint validation (fixed Town03 seeds)")
    files["figure2_validation_performance"] = _save_figure(fig, figure_dir, "figure2_validation_performance")

    # Figure 3: rate denominators are explicit and separate from counts.
    fig, (ax_rate, ax_count) = plt.subplots(1, 2, figsize=(9.4, 4.5))
    labels = [run["algorithm"] for run in runs]
    x = np.arange(len(runs))
    width = 0.35
    for offset, key, label, color in [
        (-width / 2, "collision_rate_among_valid_episodes", "Collision / valid episodes", "#b6413e"),
        (width / 2, "timeout_rate_among_valid_episodes", "Timeout / valid episodes", "#d69e2e"),
    ]:
        vals = [_evaluation_summary(run)[key] for run in runs]
        ax_rate.bar(x + offset, [v or 0 for v in vals], width, label=label, color=color)
        for pos, value in zip(x + offset, vals):
            ax_rate.text(pos, (value or 0) + 0.02, "n/a" if value is None else f"{value:.2f}",
                         ha="center", fontsize=8)
    ax_rate.set_xticks(x, labels)
    ax_rate.set_ylim(0, 1.15)
    ax_rate.set_title("Rates among completed episodes")
    ax_rate.legend(fontsize=8)
    ax_rate.grid(axis="y", alpha=0.25)
    valid = [_evaluation_summary(run)["valid_episodes"] for run in runs]
    failed = [_evaluation_summary(run)["failed_or_incomplete_episodes"] for run in runs]
    ax_count.bar(x - width / 2, valid, width, label="Valid/completed", color="#3973ac")
    ax_count.bar(x + width / 2, failed, width, label="Failed/incomplete", color="#777777")
    ax_count.set_xticks(x, labels)
    ax_count.set_title("Town03 evaluation episode counts")
    ax_count.set_ylabel("Episodes")
    ax_count.legend(fontsize=8)
    ax_count.grid(axis="y", alpha=0.25)
    fig.suptitle("Driving safety and reliability")
    files["figure3_safety_reliability"] = _save_figure(fig, figure_dir, "figure3_safety_reliability")

    # Figure 4: realized selected_count proportions and pool availability.
    fig, (ax_group, ax_pool) = plt.subplots(1, 2, figsize=(9.4, 4.5))
    group_width = 0.24
    for index, size in enumerate((0, 1, 2)):
        proportions = [_evaluation_summary(run)["group_size_proportions"].get(str(size)) for run in runs]
        positions = x + (index - 1) * group_width
        bars = ax_group.bar(positions, [v or 0 for v in proportions], group_width,
                            label=f"selected_count={size}")
        for bar, value in zip(bars, proportions):
            if value is not None:
                ax_group.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                              f"{value:.2f}", ha="center", fontsize=7)
    ax_group.set_xticks(x, labels)
    ax_group.set_ylim(0, 1.2)
    ax_group.set_title("Agent-step group-size proportions")
    ax_group.set_ylabel("Proportion of recorded selector decisions")
    ax_group.legend(fontsize=8)
    ax_group.grid(axis="y", alpha=0.25)
    avail = [_evaluation_summary(run)["candidate_pool_availability_rate"] for run in runs]
    ax_pool.bar(x, [v or 0 for v in avail], color=[ALGORITHM_COLORS.get(a, "#666666") for a in labels])
    for xpos, value in zip(x, avail):
        ax_pool.text(xpos, (value or 0) + 0.02, "n/a" if value is None else f"{value:.2f}",
                     ha="center", fontsize=8)
    ax_pool.set_xticks(x, labels)
    ax_pool.set_ylim(0, 1.15)
    ax_pool.set_title("Candidate pool available")
    ax_pool.set_ylabel("Agent decisions with ≥1 eligible candidate / recorded selector decisions")
    ax_pool.grid(axis="y", alpha=0.25)
    fig.suptitle("Realized teammate group sizes (configured cap k=2)")
    files["figure4_realized_group_size"] = _save_figure(fig, figure_dir, "figure4_realized_group_size")

    # Figure 5: outcomes plus failed/incomplete episodes as explicit categories.
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    outcomes = ("success", "timeout", "collision", "other", "failed/incomplete")
    outcome_colors = ("#3b8f5a", "#d69e2e", "#b6413e", "#7d6a9f", "#777777")
    for index, (outcome, color) in enumerate(zip(outcomes, outcome_colors)):
        values = []
        for run in runs:
            rows = run["evaluation"]
            if outcome == "failed/incomplete":
                value = sum(row.get("status") != "complete" for row in rows)
            else:
                value = sum(row.get("status") == "complete" and row.get("outcome") == outcome for row in rows)
            values.append(value)
        ax.bar(x, values, bottom=[0] * len(x), color=color, alpha=0.86, label=outcome) if index == 0 else None
        if index > 0:
            bottoms = []
            for run in runs:
                rows = run["evaluation"]
                bottoms.append(sum(row.get("status") == "complete" and row.get("outcome") in outcomes[:index]
                                   for row in rows) + (sum(row.get("status") != "complete" for row in rows)
                                   if "failed/incomplete" in outcomes[:index] else 0))
            ax.bar(x, values, bottom=bottoms, color=color, alpha=0.86, label=outcome)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Evaluation episodes")
    ax.set_title("Recorded Town03 episode outcomes")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    files["figure5_episode_outcomes"] = _save_figure(fig, figure_dir, "figure5_episode_outcomes")
    return files


def generate_experiment_report(experiment_dir: str | Path) -> dict[str, Any]:
    run = _load_run(experiment_dir)
    figure_dir = run["root"] / "figures"
    figure_files = _render_figures([run], figure_dir)
    summary = {
        "experiment_id": run["experiment_id"],
        "algorithm": run["algorithm"],
        "training_seeds": run["config"].get("training_seeds", []),
        "validation_seeds": run["config"].get("validation_seeds", []),
        "scenario": run["config"].get("scenario"),
        "town": run["config"].get("town"),
        "config_reference": str(run["root"] / "config.json"),
        "provenance_reference": str(run["root"] / "provenance.json"),
        "training_metrics_reference": str(run["root"] / "training_metrics.csv"),
        "validation_metrics_reference": str(run["root"] / "validation_metrics.csv"),
        "evaluation_metrics_reference": str(run["root"] / "town03_evaluation.csv"),
        "selected_checkpoint": run["provenance"].get("selected_checkpoint"),
        "evaluation_metrics": _evaluation_summary(run),
        "evaluation_metrics_by_training_seed": _evaluation_by_training_seed(run),
        "training_episode_count": len(run["training"]),
        "training_failed_or_excluded_count": sum(row.get("status") in {"failed", "excluded"} for row in run["training"]),
        "validation_episode_count": len(run["validation"]),
        "validation_failed_or_excluded_count": sum(row.get("status") != "complete" for row in run["validation"]),
        "generated_figures": [
            {"key": key, "description": FIGURE_DESCRIPTIONS[key], "files": files}
            for key, files in figure_files.items()
        ],
        "limitations": [],
    }
    if not run["evaluation"]:
        summary["limitations"].append("Town03 evaluation rows were not recorded; evaluation figures contain no metrics.")
    if not run["validation"]:
        summary["limitations"].append("Validation rows were not recorded; validation comparison metrics are unavailable.")
    if not summary["evaluation_metrics"]["group_size_proportions"]:
        summary["limitations"].append("Realized group-size counts were not recorded in evaluation episodes.")
    out = run["root"] / "results_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def generate_comparison(experiment_dirs: list[str | Path], output_dir: str | Path) -> dict[str, Any]:
    runs = [_load_run(path) for path in experiment_dirs]
    runs.sort(key=lambda run: ALGORITHM_ORDER.index(run["algorithm"]) if run["algorithm"] in ALGORITHM_ORDER else 99)
    output = Path(output_dir).resolve()
    figures = _render_figures(runs, output / "figures")
    summary = {
        "comparison_id": output.name,
        "experiments": [
            {"experiment_id": run["experiment_id"], "algorithm": run["algorithm"],
             "config_reference": str(run["root"] / "config.json"),
             "provenance_reference": str(run["root"] / "provenance.json"),
             "evaluation_metrics_reference": str(run["root"] / "town03_evaluation.csv"),
             "evaluation_metrics": _evaluation_summary(run)}
            for run in runs
        ],
        "generated_figures": [
            {"key": key, "description": FIGURE_DESCRIPTIONS[key], "files": paths}
            for key, paths in figures.items()
        ],
        "note": "Derived automatically from source JSON/CSV; no values are entered manually.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    result = generate_comparison(args.experiments, args.output_dir)
    print(json.dumps({"comparison_id": result["comparison_id"],
                      "figures": result["generated_figures"],
                      "results_summary": str(Path(args.output_dir) / "results_summary.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
