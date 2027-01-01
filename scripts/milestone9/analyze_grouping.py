"""Paired analysis of the frozen teammate-selection study (M2.29). No CARLA.

Question: does learned selection improve cooperative driving *beyond the effect
of group size*?

Rules that keep the answer honest:

- Every comparison is paired: same policy, town, scenario seed and control.
- If any strategy of a block is invalid, the whole block is excluded and listed.
- Development (Town03) and held-out results are never combined. Only held-out
  results can answer the question, and only when every planned block was run.
- The primary test uses the group-size-matched condition, and only if realized
  sizes are *shown* to be equal (their interval lies inside the tolerance).
- Agent-steps are never independent samples. Intervals resample training seeds
  within each algorithm and scenarios within each town.
- p-values are calculated only for the two primary comparisons (Holm-corrected).
- With few training seeds or scenarios the result is labelled exploratory, and
  no significance is claimed.

An *improvement* is always oriented so that positive means the first strategy
did better. For example, fewer collisions is a positive improvement.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from grouping.size_matched import MATCHED_FIXED_RADIUS, NATURAL
from scripts.milestone9.config import Milestone9Config
from scripts.milestone9.logging import atomic_write_csv, atomic_write_json, atomic_write_text, sha256_file
from scripts.milestone9.protocol import (
    METRICS,
    ProtocolError,
    analysis_source_changes,
    find_replicate,
    load_frozen_protocol,
)

COMPARISONS: tuple[tuple[str, str], ...] = (
    ("learned_k", "fixed_radius_k"),
    ("learned_k", "random_k"),
    ("fixed_radius_k", "random_k"),
)
PRIMARY_COMPARISONS = COMPARISONS[:2]
GROUP_FIELDS = ("mean_group_size", "mean_candidate_count", "candidate_availability",
                "selection_frequency")
SIZE_BINS: tuple[tuple[str, float, float], ...] = (
    ("0.0-0.5", 0.0, 0.5), ("0.5-1.0", 0.5, 1.0),
    ("1.0-1.5", 1.0, 1.5), ("1.5-2.0", 1.5, math.inf),
)


class AnalysisError(RuntimeError):
    """The inputs cannot be analysed without risking a wrong conclusion."""


# ---- loading ---------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: Any) -> float:
    """Return a finite float, or NaN when the value is missing."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _mean(values: Iterable[Any]) -> Optional[float]:
    finite = [number for number in map(_number, values) if math.isfinite(number)]
    return float(np.mean(finite)) if finite else None


def _stage(town: str, protocol: Mapping[str, Any]) -> str:
    return "development" if town == protocol["evaluation"]["development_town"] else "heldout"


def episode_row(episode: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, Any]:
    """Return one strategy's results for one block."""
    ending = episode.get("termination") or {}
    team = episode.get("team_metrics") or {}
    grouping = episode.get("grouping_metrics") or {}
    channel = ((episode.get("communication_metrics") or {}).get("v2x_episode") or {}).get("episode") or {}
    sent = _number(channel.get("sent"))
    sizes = grouping.get("group_size_counts") or {}
    return {
        **block,
        "strategy": episode["strategy"],
        "team_success": float(bool(ending.get("success"))),
        "collision": float(bool(ending.get("collision"))),
        "timeout": float(bool(ending.get("timeout"))),
        **{key: _number(team.get(key)) for key in (
            "route_progress", "agent_goal_fraction", "team_reward_total", "duration_steps")},
        **{key: _number(grouping.get(key)) for key in GROUP_FIELDS},
        "decisions": int(grouping.get("decisions") or 0),
        "cold_start_decisions": int(grouping.get("cold_start_decisions") or 0),
        **{f"group_size_{size}": int(sizes.get(str(size)) or 0) for size in (0, 1, 2)},
        "v2x_delivery_ratio": _number(channel.get("delivered")) / sent if sent > 0 else math.nan,
        "v2x_mean_age": _number(channel.get("mean_age")),
    }


def load_experiment(
    directory: str | Path, frozen: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the valid episode rows and the excluded blocks of one experiment."""
    base = Path(directory)
    cfg = Milestone9Config.from_dict(_read_json(base / "metadata" / "config.json"))
    if cfg.frozen_protocol_sha256 != frozen["payload_sha256"]:
        raise AnalysisError(f"{base} was not run under this frozen protocol")
    replicate = find_replicate(frozen, cfg)
    manifest = _read_json(base / "metadata" / "manifest.json")
    recorded = {
        str(item["path"]).replace("\\", "/"): item["sha256"] for item in manifest.get("files", [])
    }
    rows, excluded = [], []
    for path in sorted((base / "summaries").glob("*.json")):
        if path.name == "experiment_summary.json":
            continue
        pair = _read_json(path)
        block = {
            "stage": _stage(cfg.environment.town, frozen["payload"]["protocol"]),
            "replicate": replicate["replicate_id"], "algorithm": replicate["algorithm"],
            "training_seed": replicate["training_seed"], "town": cfg.environment.town,
            "control": cfg.environment.group_size_control,
            "scenario_seed": int(pair["scenario_seed"]),
            "episode_index": int(pair["episode_index"]),
        }
        if not pair.get("valid_for_analysis"):
            issues = (pair.get("validation") or {}).get("issues") or []
            reasons = sorted({str(issue.get("field")) for issue in issues})
            excluded.append({**block, "reasons": "; ".join(reasons) or "not valid for analysis"})
            continue
        for strategy in cfg.strategies:
            episode_id = pair["episodes"][strategy]["episode_id"]
            episode_path = base / "episodes" / f"{episode_id}.json"
            expected = recorded.get(f"episodes/{episode_id}.json")
            if expected is None or not episode_path.is_file() or sha256_file(episode_path) != expected:
                raise AnalysisError(f"episode file is missing or was modified: {episode_path}")
            rows.append(episode_row(_read_json(episode_path), block))
    return rows, excluded


def _block_key(row: Mapping[str, Any]) -> tuple:
    return (row["stage"], row["replicate"], row["town"], row["control"],
            row["scenario_seed"], row["episode_index"])


def planned_blocks(frozen: Mapping[str, Any]) -> set[tuple]:
    """Every block that the frozen protocol says must be run."""
    payload = frozen["payload"]
    evaluation = payload["protocol"]["evaluation"]
    stages = (
        ("development", [evaluation["development_town"]], evaluation["development_seeds"]),
        ("heldout", evaluation["heldout_towns"], evaluation["heldout_seeds"]),
    )
    return {
        (stage, replicate["replicate_id"], town, control, seed, episode)
        for stage, towns, seeds in stages
        for replicate, town, control, seed, episode in product(
            payload["replicates"], towns,
            payload["protocol"]["grouping"]["group_size_controls"], seeds,
            range(evaluation["episodes_per_seed"]))
    }


def check_rows(rows: Sequence[Mapping[str, Any]], excluded: Sequence[Mapping[str, Any]]) -> None:
    """Reject repeated or incomplete blocks."""
    seen: set[tuple] = set()
    blocks: dict[tuple, set[str]] = {}
    for row in rows:
        key = (*_block_key(row), row["strategy"])
        if key in seen:
            raise AnalysisError(f"the same episode appears more than once: {key}")
        seen.add(key)
        blocks.setdefault(_block_key(row), set()).add(row["strategy"])
    needed = {strategy for pair in COMPARISONS for strategy in pair}
    incomplete = [key for key, strategies in blocks.items() if strategies != needed]
    if incomplete:
        raise AnalysisError(f"blocks without all three strategies: {incomplete[:3]}")
    excluded_keys = [_block_key(row) for row in excluded]
    repeated = set(excluded_keys) & set(blocks)
    if repeated or len(set(excluded_keys)) != len(excluded_keys):
        raise AnalysisError("a block appears in more than one experiment")


# ---- paired statistics -----------------------------------------------------
class PairedDesign:
    """Paired differences as a policies x scenarios table.

    Policies are grouped by algorithm, and scenarios by town. Excluded blocks
    are NaN. Resampling whole rows and whole columns keeps the dependence
    between episodes that share a policy or a scenario.
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]], first: str, second: str):
        self._value: dict[tuple, Mapping[str, Any]] = {
            (row["replicate"], self._scenario(row), row["strategy"]): row for row in rows
        }
        self.first, self.second = first, second
        self.policies = sorted({(row["algorithm"], row["replicate"]) for row in rows})
        self.scenarios = sorted({self._scenario(row) for row in rows})

    @staticmethod
    def _scenario(row: Mapping[str, Any]) -> tuple:
        return (row["town"], row["scenario_seed"], row["episode_index"])

    def difference(self, field: str, sign: int = 1) -> np.ndarray:
        """Return ``sign * (first - second)`` for every policy and scenario."""
        table = np.full((len(self.policies), len(self.scenarios)), np.nan)
        for (i, (_, replicate)), (j, scenario) in product(
                enumerate(self.policies), enumerate(self.scenarios)):
            first = self._value.get((replicate, scenario, self.first))
            second = self._value.get((replicate, scenario, self.second))
            if first is not None and second is not None:
                table[i, j] = sign * (_number(first[field]) - _number(second[field]))
        return table

    def weights(self, rng: np.random.Generator, resamples: int) -> tuple[np.ndarray, np.ndarray]:
        """Return bootstrap counts for policies and for scenarios."""
        def stratified(labels: Sequence[str]) -> np.ndarray:
            counts = np.zeros((resamples, len(labels)))
            for label in sorted(set(labels)):
                index = [i for i, item in enumerate(labels) if item == label]
                size = len(index)
                counts[:, index] = rng.multinomial(size, np.full(size, 1.0 / size), size=resamples)
            return counts

        return (stratified([algorithm for algorithm, _ in self.policies]),
                stratified([town for town, _, _ in self.scenarios]))


def _interval(samples: np.ndarray, alpha: float) -> tuple[Optional[float], Optional[float]]:
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        return None, None
    low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def _weighted_sum(weights: tuple[np.ndarray, np.ndarray], table: np.ndarray) -> np.ndarray:
    return np.einsum("br,rs,bs->b", weights[0], table, weights[1], optimize=True)


def bootstrap_mean(
    table: np.ndarray, weights: tuple[np.ndarray, np.ndarray], alpha: float
) -> dict[str, Any]:
    """Mean paired difference with its crossed-bootstrap interval."""
    present = np.isfinite(table)
    if not present.any():
        return {"estimate": None, "ci_low": None, "ci_high": None, "blocks": 0}
    totals = _weighted_sum(weights, np.where(present, table, 0.0))
    counts = _weighted_sum(weights, present.astype(float))
    with np.errstate(divide="ignore", invalid="ignore"):
        samples = totals / counts
    low, high = _interval(samples, alpha)
    return {"estimate": float(table[present].mean()), "ci_low": low, "ci_high": high,
            "blocks": int(present.sum())}


def size_adjusted_effect(
    outcome: np.ndarray, size: np.ndarray, weights: tuple[np.ndarray, np.ndarray], alpha: float
) -> dict[str, Any]:
    """Estimate the paired effect when both strategies realize equal sizes.

    This is the intercept of ``outcome difference ~ group-size difference``.
    Realized size is itself affected by the strategy, so this is only
    supporting evidence. The matched condition is the main control.
    """
    present = np.isfinite(outcome) & np.isfinite(size)
    empty = {"estimate": None, "ci_low": None, "ci_high": None, "blocks": int(present.sum())}
    if present.sum() < 3 or np.ptp(size[present]) == 0.0:
        return empty
    x, y = np.where(present, size, 0.0), np.where(present, outcome, 0.0)
    n, sx, sy, sxx, sxy = (
        np.concatenate(([table.sum()], _weighted_sum(weights, table)))
        for table in (present.astype(float), x, y, x * x, x * y)
    )
    spread = n * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        intercepts = np.where(spread > 1e-12, (sy * sxx - sx * sxy) / spread, np.nan)
    if not np.isfinite(intercepts[0]):
        return empty
    low, high = _interval(intercepts[1:], alpha)
    return {**empty, "estimate": float(intercepts[0]), "ci_low": low, "ci_high": high}


def sign_flip_p_value(table: np.ndarray, rng: np.random.Generator, resamples: int) -> Optional[float]:
    """Two-sided sign-flip test over scenarios, averaged across policies.

    It is conditional on the trained policies: it does not say what would
    happen with newly trained ones. The bootstrap interval covers that, so a
    supported conclusion needs both.
    """
    present = np.isfinite(table)
    counts = present.sum(axis=0)
    used = counts > 0
    if used.sum() < 2:
        return None
    means = np.where(present, table, 0.0).sum(axis=0)[used] / counts[used]
    observed = abs(means.mean())
    if len(means) <= 14:
        signs = np.array(list(product((-1.0, 1.0), repeat=len(means))))
        return float(np.mean(np.abs(signs @ means) / len(means) >= observed - 1e-12))
    signs = rng.choice((-1.0, 1.0), size=(resamples, len(means)))
    extreme = np.abs(signs @ means) / len(means) >= observed - 1e-12
    return float((extreme.sum() + 1) / (resamples + 1))


def holm(p_values: Sequence[Optional[float]]) -> list[Optional[float]]:
    """Holm-adjusted p-values. A missing value stays missing but still counts."""
    adjusted: list[Optional[float]] = [None] * len(p_values)
    order = sorted((i for i, p in enumerate(p_values) if p is not None), key=lambda i: p_values[i])
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * float(p_values[index])))
        adjusted[index] = running
    return adjusted


def paired_effects(
    rows: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Return every paired effect, overall and for each algorithm and town."""
    primary, alpha = analysis["primary_metric"], float(analysis["alpha"])
    tolerance, resamples = float(analysis["group_size_tolerance"]), int(analysis["bootstrap_resamples"])
    results = []
    for stage in sorted({row["stage"] for row in rows}):
        stage_rows = [row for row in rows if row["stage"] == stage]
        scopes = [("all", "all")]
        scopes += [(algorithm, "all") for algorithm in sorted({r["algorithm"] for r in stage_rows})]
        scopes += [("all", town) for town in sorted({r["town"] for r in stage_rows})]
        for control, (algorithm, town) in product((MATCHED_FIXED_RADIUS, NATURAL), scopes):
            selected = [
                row for row in stage_rows if row["control"] == control
                and algorithm in ("all", row["algorithm"]) and town in ("all", row["town"])
            ]
            if not selected:
                continue
            for first, second in COMPARISONS:
                design = PairedDesign(selected, first, second)
                # The same seed everywhere, so a result does not depend on
                # which other results happen to be calculated.
                rng = np.random.default_rng(int(analysis["random_seed"]))
                weights = design.weights(rng, resamples)
                size = design.difference("mean_group_size")
                size_effect = bootstrap_mean(size, weights, alpha)
                balanced = bool(
                    size_effect["ci_low"] is not None
                    and -tolerance <= size_effect["ci_low"] and size_effect["ci_high"] <= tolerance)
                for metric, sign in METRICS.items():
                    table = design.difference(metric, sign)
                    similar = np.where(np.abs(size) <= tolerance, table, np.nan)
                    effect = bootstrap_mean(table, weights, alpha)
                    per_policy = {
                        replicate: _mean(table[i]) for i, (_, replicate) in enumerate(design.policies)}
                    is_primary = (metric == primary and (first, second) in PRIMARY_COMPARISONS
                                  and (algorithm, town) == ("all", "all"))
                    results.append({
                        "stage": stage, "control": control, "algorithm": algorithm, "town": town,
                        "first": first, "second": second, "metric": metric,
                        "primary_test": is_primary,
                        "improvement": effect["estimate"],
                        "ci_low": effect["ci_low"], "ci_high": effect["ci_high"],
                        "blocks": effect["blocks"], "policies": len(design.policies),
                        "scenarios": len(design.scenarios),
                        "policies_improved": sum((v or 0.0) > 0.0 for v in per_policy.values()),
                        "improvement_by_policy": per_policy,
                        "p_value": sign_flip_p_value(table, rng, resamples) if is_primary else None,
                        "p_holm": None,
                        "group_size_difference": size_effect["estimate"],
                        "group_size_ci_low": size_effect["ci_low"],
                        "group_size_ci_high": size_effect["ci_high"],
                        "group_size_balanced": balanced,
                        "size_adjusted": size_adjusted_effect(table, size, weights, alpha),
                        "similar_size_blocks": bootstrap_mean(similar, weights, alpha),
                    })
    # The family always has both primary comparisons, even if one p-value is
    # missing, so a missing result can never make the correction weaker.
    for stage, control in {(r["stage"], r["control"]) for r in results}:
        family = [r for r in results
                  if r["primary_test"] and (r["stage"], r["control"]) == (stage, control)]
        for item, value in zip(family, holm([r["p_value"] for r in family])):
            item["p_holm"] = value
    return results


# ---- description -----------------------------------------------------------
def strategy_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Describe each strategy within each algorithm, town and control."""
    keys = ("stage", "control", "town", "algorithm", "strategy")
    fields = (*METRICS, "duration_steps", *GROUP_FIELDS, "v2x_delivery_ratio", "v2x_mean_age")
    output = []
    for key in sorted({tuple(row[k] for k in keys) for row in rows}):
        selected = [row for row in rows if tuple(row[k] for k in keys) == key]
        by_seed = {
            seed: _mean(row["team_reward_total"] for row in selected if row["training_seed"] == seed)
            for seed in sorted({row["training_seed"] for row in selected})
        }
        values = [value for value in by_seed.values() if value is not None]
        output.append({
            **dict(zip(keys, key)), "episodes": len(selected), "training_seeds": len(by_seed),
            **{field: _mean(row[field] for row in selected) for field in fields},
            "team_reward_sd_between_training_seeds": (
                float(np.std(values, ddof=1)) if len(values) > 1 else None),
        })
    return output


def size_conditioned(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Describe performance within ranges of an episode's mean realized size.

    Descriptive only: a strategy affects both its group size and its outcome.
    """
    output = []
    for stage, control, strategy in sorted({(r["stage"], r["control"], r["strategy"]) for r in rows}):
        selected = [r for r in rows
                    if (r["stage"], r["control"], r["strategy"]) == (stage, control, strategy)]
        for label, low, high in SIZE_BINS:
            inside = [r for r in selected if low <= r["mean_group_size"] < high]
            output.append({
                "stage": stage, "control": control, "strategy": strategy,
                "mean_group_size_range": label, "episodes": len(inside),
                **{metric: _mean(r[metric] for r in inside) for metric in METRICS},
            })
    return output


def size_distribution(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Share of decisions (after the first) with 0, 1 and 2 teammates."""
    output = []
    for stage, control, strategy in sorted({(r["stage"], r["control"], r["strategy"]) for r in rows}):
        selected = [r for r in rows
                    if (r["stage"], r["control"], r["strategy"]) == (stage, control, strategy)]
        counts = [sum(r[f"group_size_{size}"] for r in selected) for size in (0, 1, 2)]
        total = sum(counts)
        output.append({
            "stage": stage, "control": control, "strategy": strategy, "decisions": total,
            **{f"share_size_{size}": (count / total if total else None)
               for size, count in enumerate(counts)},
        })
    return output


# ---- conclusion ------------------------------------------------------------
def evidence_level(rows: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any]) -> dict[str, Any]:
    """Return "confirmatory" only if there is enough independent evidence.

    Training seeds are counted within each algorithm. Three algorithms with two
    seeds each are not six independent copies of the same experiment.
    """
    heldout = [row for row in rows if row["stage"] == "heldout"]

    def smallest(group: str, item: Any) -> int:
        groups: dict[str, set] = {}
        for row in heldout:
            groups.setdefault(row[group], set()).add(item(row))
        return min((len(values) for values in groups.values()), default=0)

    seeds = smallest("algorithm", lambda row: row["training_seed"])
    scenarios = smallest("town", lambda row: row["scenario_seed"])
    enough = (seeds >= analysis["minimum_replicates_confirmatory"]
              and scenarios >= analysis["minimum_scenarios_confirmatory"])
    return {
        "level": "confirmatory" if enough else "exploratory",
        "training_seeds_per_algorithm": seeds, "scenarios_per_town": scenarios,
        "required_training_seeds_per_algorithm": analysis["minimum_replicates_confirmatory"],
        "required_scenarios_per_town": analysis["minimum_scenarios_confirmatory"],
    }


def research_verdict(
    effects: Sequence[Mapping[str, Any]], evidence: Mapping[str, Any],
    analysis: Mapping[str, Any], missing_heldout: int,
) -> dict[str, Any]:
    """Apply the pre-declared rules to the held-out results."""
    def primary(control: str) -> list[Mapping[str, Any]]:
        return [e for e in effects if e["stage"] == "heldout" and e["control"] == control
                and e["algorithm"] == "all" and e["town"] == "all"
                and e["metric"] == analysis["primary_metric"]
                and (e["first"], e["second"]) in PRIMARY_COMPARISONS]

    def improves_on_both(items: Sequence[Mapping[str, Any]]) -> bool:
        return len(items) == len(PRIMARY_COMPARISONS) and all(
            e["ci_low"] is not None and e["ci_low"] > 0.0
            and e["p_holm"] is not None and e["p_holm"] < analysis["alpha"] for e in items)

    matched, natural = primary(MATCHED_FIXED_RADIUS), primary(NATURAL)
    if missing_heldout:
        return {"status": "not_answerable",
                "reason": f"{missing_heldout} planned held-out blocks have not been run. "
                          "Do not read conclusions from partial results."}
    if len(matched) != len(PRIMARY_COMPARISONS) or any(e["improvement"] is None for e in matched):
        return {"status": "not_answerable",
                "reason": "there are no valid group-size-matched held-out results"}
    if not all(e["group_size_balanced"] for e in matched):
        return {"status": "not_answerable",
                "reason": "realized group sizes were not shown to be equal in the matched "
                          "condition, so group size cannot be ruled out"}
    if evidence["level"] != "confirmatory":
        directions = ", ".join(
            f"{e['improvement']:+.3f} against {e['second']}" for e in matched)
        return {"status": "exploratory_only",
                "reason": f"there are only {evidence['training_seeds_per_algorithm']} training seeds "
                          f"per algorithm and {evidence['scenarios_per_town']} scenarios per town, "
                          "which is too few for a confirmatory conclusion. Observed improvement of "
                          f"learned_k in {analysis['primary_metric']} (not a significance claim): "
                          f"{directions}."}
    if improves_on_both(matched):
        return {"status": "supported",
                "reason": "learned_k improved on both baselines with realized group sizes shown to be equal"}
    if improves_on_both(natural):
        return {"status": "not_separable_from_group_size",
                "reason": "learned_k improved on both baselines only without group-size control, so "
                          "the advantage cannot be separated from the effect of group size"}
    return {"status": "not_supported",
            "reason": "learned_k was not shown to improve on both baselines at equal group size. "
                      "This does not prove that there is no effect."}


# ---- output ----------------------------------------------------------------
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
CONTROL_STYLE = {
    MATCHED_FIXED_RADIUS: ("#257de0", "o", "Group size matched (primary)"),
    NATURAL: ("#f47230", "s", "Natural group size"),
}
SIZE_COLORS = ("#84b9f3", "#257de0", "#0f4a96")


def render_figures(
    rows: Sequence[Mapping[str, Any]], effects: Sequence[Mapping[str, Any]],
    distribution: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any], directory: Path,
) -> list[str]:
    """Draw the figures of each stage. Each one has its data in a CSV file."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric = analysis["primary_metric"]
    files: list[str] = []

    def style(ax) -> None:
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)

    def save(fig, name: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            path = directory / f"{name}.{extension}"
            fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
            files.append(str(path))
        plt.close(fig)

    with plt.rc_context({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT}):
        for stage in sorted({row["stage"] for row in rows}):
            where = "Town03 development" if stage == "development" else "held-out towns"

            # 1. Paired effects and their uncertainty.
            fig, ax = plt.subplots(figsize=(8.2, 3.8))
            for control, (color, marker, label) in CONTROL_STYLE.items():
                offset = -0.14 if control == MATCHED_FIXED_RADIUS else 0.14
                for y, (first, second) in enumerate(COMPARISONS):
                    item = next((e for e in effects if (
                        e["stage"], e["control"], e["algorithm"], e["town"], e["first"],
                        e["second"], e["metric"]) == (
                        stage, control, "all", "all", first, second, metric)), None)
                    if item is None or item["improvement"] is None:
                        continue
                    if item["ci_low"] is not None:
                        ax.plot([item["ci_low"], item["ci_high"]], [y + offset] * 2,
                                color=color, linewidth=2, solid_capstyle="round", zorder=2)
                    ax.plot([item["improvement"]], [y + offset], marker=marker, markersize=9,
                            color=color, markeredgecolor="white", markeredgewidth=2,
                            linestyle="none", zorder=3, label=label if y == 0 else None)
            ax.axvline(0.0, color=MUTED, linewidth=1, zorder=1)
            ax.set_yticks(range(len(COMPARISONS)), [f"{a} vs {b}" for a, b in COMPARISONS])
            ax.set_ylim(len(COMPARISONS) - 0.5, -0.5)
            ax.grid(axis="x", color=GRID, linewidth=1)
            ax.set_xlabel(f"Paired improvement in {metric} (right of 0: the first strategy is better)")
            ax.set_title(f"Paired effects, {where}: mean and "
                         f"{100 * (1 - analysis['alpha']):g}% bootstrap interval", loc="left")
            style(ax)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
            save(fig, f"{stage}_figure1_paired_effects")

            # 2. Realized group sizes.
            fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
            names = [strategy for strategy in ("learned_k", "fixed_radius_k", "random_k")]
            for ax, control in zip(axes, CONTROL_STYLE):
                shares = {d["strategy"]: d for d in distribution
                          if (d["stage"], d["control"]) == (stage, control)}
                for y, name in enumerate(names):
                    left = 0.0
                    for size, color in enumerate(SIZE_COLORS):
                        share = (shares.get(name) or {}).get(f"share_size_{size}") or 0.0
                        ax.barh(y, share, left=left, height=0.5, color=color, edgecolor="white",
                                linewidth=2, label=(
                                    f"{size} teammate{'' if size == 1 else 's'}" if y == 0 else None))
                        if share >= 0.12:
                            ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center",
                                    color=TEXT if size == 0 else "white", fontsize=9)
                        left += share
                ax.set_title(CONTROL_STYLE[control][2], loc="left")
                ax.set_xlim(0, 1)
                ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
                ax.set_xlabel("Share of decisions (first decision excluded)")
                ax.set_yticks(range(len(names)), names)
                style(ax)
            axes[0].set_ylim(len(names) - 0.5, -0.5)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, frameon=False, loc="upper center",
                       bbox_to_anchor=(0.5, 0.0), ncol=3)
            fig.suptitle(f"Realized group size, {where}", x=0.01, ha="left")
            fig.tight_layout(w_pad=4)
            save(fig, f"{stage}_figure2_group_size")

            # 3. Does the outcome difference follow the group-size difference?
            fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharex=True, sharey=True)
            for ax, (first, second) in zip(axes, PRIMARY_COMPARISONS):
                for control, (color, marker, label) in CONTROL_STYLE.items():
                    selected = [r for r in rows if (r["stage"], r["control"]) == (stage, control)]
                    if not selected:
                        continue
                    design = PairedDesign(selected, first, second)
                    ax.scatter(design.difference("mean_group_size").ravel(),
                               design.difference("team_reward_total").ravel(), s=42, marker=marker,
                               color=color, alpha=0.75, edgecolors="white", linewidths=1, label=label)
                ax.axhline(0.0, color=MUTED, linewidth=1, zorder=1)
                ax.axvline(0.0, color=MUTED, linewidth=1, zorder=1)
                ax.grid(color=GRID, linewidth=1)
                ax.set_title(f"{first} vs {second}", loc="left")
                ax.set_xlabel("Difference in mean realized group size")
                style(ax)
            axes[0].set_ylabel("Difference in team return")
            handles, labels = axes[0].get_legend_handles_labels()
            if handles:
                fig.legend(handles, labels, frameon=False, loc="upper center",
                           bbox_to_anchor=(0.5, 0.0), ncol=2)
            fig.suptitle(f"Group size and team return, {where} (one point per paired block)",
                         x=0.01, ha="left")
            fig.tight_layout()
            save(fig, f"{stage}_figure3_size_vs_return")
    return files


def _format(value: Optional[float], spec: str = "+.3f") -> str:
    return "n/a" if value is None else format(value, spec)


def write_report(result: Mapping[str, Any], path: Path) -> None:
    """Write a short report from the calculated results only."""
    analysis, evidence, verdict = result["analysis_plan"], result["evidence"], result["verdict"]
    lines = [
        "# Teammate-selection analysis", "",
        "Generated by `scripts.milestone9.analyze_grouping`. Every value comes from recorded runs.", "",
        "**Question:** does learned selection improve cooperative driving beyond group size alone?", "",
        f"**Metric plan:** primary `{analysis['primary_metric']}`; "
        f"secondary `{analysis.get('secondary_metric', 'none')}` (descriptive only).", "",
        f"## Result: `{verdict['status']}`", "", verdict["reason"], "",
        "## Evidence", "",
        f"- Level: **{evidence['level']}** "
        f"({evidence['training_seeds_per_algorithm']} training seeds per algorithm, "
        f"{evidence['required_training_seeds_per_algorithm']} needed; "
        f"{evidence['scenarios_per_town']} scenarios per held-out town, "
        f"{evidence['required_scenarios_per_town']} needed).",
    ]
    for stage, item in result["coverage"].items():
        lines.append(f"- {stage}: {item['valid']} valid, {item['excluded']} excluded and "
                     f"{item['missing']} missing of {item['planned']} planned blocks.")
    if result["changed_analysis_files"]:
        lines.append("- **Deviation:** these analysis files changed after the freeze: "
                     + ", ".join(result["changed_analysis_files"]) + ". Explain why in the final report.")
    level = f"{100 * (1 - analysis['alpha']):g}%"
    for stage in result["coverage"]:
        effects = [e for e in result["effects"] if e["stage"] == stage and e["algorithm"] == "all"
                   and e["town"] == "all" and e["metric"] == analysis["primary_metric"]]
        if not effects:
            continue
        lines += [
            "", f"## Paired effects on `{analysis['primary_metric']}`: {stage}", "",
            "Positive means the first strategy is better. *Size-adjusted* is supporting evidence only.", "",
            f"| Control | Comparison | Improvement ({level} interval) | Holm p | "
            "Policies improved | Group-size difference | Sizes shown equal | Size-adjusted |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in effects:
            lines.append(
                f"| {e['control']} | {e['first']} vs {e['second']} | {_format(e['improvement'])} "
                f"({_format(e['ci_low'])} to {_format(e['ci_high'])}) | {_format(e['p_holm'], '.3f')} | "
                f"{e['policies_improved']}/{e['policies']} | {_format(e['group_size_difference'])} "
                f"({_format(e['group_size_ci_low'])} to {_format(e['group_size_ci_high'])}) | "
                f"{'yes' if e['group_size_balanced'] else 'no'} | "
                f"{_format(e['size_adjusted']['estimate'])} |")
    lines += [
        "", "## How to read this", "",
        "- Intervals resample training seeds within each algorithm and scenarios within each town. "
        "With few training seeds they are unreliable and usually too narrow.",
        "- **Never use a p-value on its own.** It ignores differences between trained policies, so "
        "it can be small even without a real average effect. A supported result also needs its "
        "interval to exclude zero. While the evidence level is exploratory, no result shows "
        "significance.",
        "- Seeds match the starting scenarios. CARLA trajectories can still differ afterwards.",
        "- The policies were trained with `nearest_k`, which is closest to `fixed_radius_k` and "
        "may favour it.",
        "- Results apply to the tested towns, policies and baseline V2X channel only.", "",
    ]
    atomic_write_text(path, "\n".join(lines))


def analyze(
    experiments: Sequence[str | Path], frozen_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Analyse finished experiments and write tables, figures and a report."""
    output = Path(output_dir)
    if output.exists():
        raise AnalysisError(f"refusing to overwrite {output}; choose a new output directory")
    # The runs already passed the code check. Here, only integrity is needed.
    frozen = load_frozen_protocol(frozen_path, check_runtime=False)
    plan = frozen["payload"]["protocol"]["analysis"]
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for directory in experiments:
        new_rows, new_excluded = load_experiment(directory, frozen)
        rows += new_rows
        excluded += new_excluded
    check_rows(rows, excluded)
    if not rows:
        raise AnalysisError("there are no valid blocks to analyse")

    planned = planned_blocks(frozen)
    valid, removed = {_block_key(r) for r in rows}, {_block_key(r) for r in excluded}
    if (valid | removed) - planned:
        raise AnalysisError("the results contain blocks that are not in the frozen protocol")
    coverage = {
        stage: {
            "planned": sum(key[0] == stage for key in planned),
            "valid": sum(key[0] == stage for key in valid),
            "excluded": sum(key[0] == stage for key in removed),
            "missing": sum(key[0] == stage for key in planned - valid - removed),
        } for stage in ("development", "heldout")
    }
    effects = paired_effects(rows, plan)
    evidence = evidence_level(rows, plan)
    distribution = size_distribution(rows)
    result: dict[str, Any] = {
        "frozen_protocol_sha256": frozen["payload_sha256"],
        "analysis_plan": plan,
        "changed_analysis_files": analysis_source_changes(frozen),
        "experiments": [str(path) for path in experiments],
        "coverage": coverage, "evidence": evidence,
        "verdict": research_verdict(effects, evidence, plan, coverage["heldout"]["missing"]),
        "effects": effects,
    }
    flat = [
        {**{k: v for k, v in e.items() if not isinstance(v, dict)},
         **{f"{name}_{k}": v for name in ("size_adjusted", "similar_size_blocks")
            for k, v in e[name].items()}}
        for e in effects
    ]
    for name, table in (
        ("episodes", rows), ("excluded_blocks", excluded),
        ("strategy_summary", strategy_summary(rows)), ("paired_effects", flat),
        ("group_size_distribution", distribution), ("size_conditioned", size_conditioned(rows)),
    ):
        atomic_write_csv(output / f"{name}.csv", table)
    result["figures"] = render_figures(rows, effects, distribution, plan, output / "figures")
    atomic_write_json(output / "results.json", result)
    write_report(result, output / "report.md")
    return result


def find_experiments(roots: Sequence[str | Path]) -> list[Path]:
    """Return every experiment folder directly inside the given folders."""
    found = sorted(
        path.parent.parent for root in roots for path in Path(root).glob("*/metadata/config.json"))
    if not found:
        raise AnalysisError(f"no experiments found in {[str(root) for root in roots]}")
    return found


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse the frozen teammate-selection study (no CARLA).")
    parser.add_argument("--frozen", required=True, help="Frozen protocol file.")
    parser.add_argument("--results-roots", nargs="+", required=True,
                        help="Folders that contain paired experiments, for example results/m228.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        result = analyze(find_experiments(args.results_roots), args.frozen, args.output_dir)
    except (AnalysisError, ProtocolError) as exc:
        print(f"Analysis stopped: {exc}")
        return 1
    print(json.dumps({
        "verdict": result["verdict"], "evidence": result["evidence"],
        "coverage": result["coverage"], "report": str(Path(args.output_dir) / "report.md"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
