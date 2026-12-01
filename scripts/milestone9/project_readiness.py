"""CARLA-free project/training readiness gate for grouping studies.

An algorithm only counts as reproduced in CARLA if its ``evidence`` folder is a
finished training run that passed its own checks. Changing the flag in the
configuration is not enough.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from envs.towns import SUPPORTED_TOWNS

REQUIRED_VARIANTS = {"fixed_radius_k", "random_k", "learned_k"}
CHECKPOINT_RULE = "highest_mean_complete_episode_team_reward_total_among_generation_centers"
REQUIRED_REPRODUCTIONS = {"vdn", "qmix", "mappo"}
SUPPORTED_RUNNER_TOWNS = set(SUPPORTED_TOWNS)


def reproduction_problem(algorithm: str, status: Mapping[str, Any], root: Path) -> str | None:
    """Return why an algorithm's CARLA reproduction is not shown, or None."""
    if status.get("carla_reproduced") is not True:
        return "CARLA reproduction is a project requirement and remains incomplete"
    evidence = status.get("evidence")
    if not isinstance(evidence, str) or not evidence:
        return "carla_reproduced is true, but no evidence folder is given"
    path = root / evidence / "provenance.json"
    if not path.is_file():
        return f"evidence not found: {path}"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("algorithm") != algorithm or record.get("carla_reproduced") is not True:
        return f"{path} is not a verified CARLA run of {algorithm}"
    return None


def check_readiness(config: Mapping[str, Any], *, repo_root: str | Path = ".") -> dict[str, Any]:
    """Return actionable requirements; never contact CARLA or launch training."""
    root = Path(repo_root)
    issues: list[str] = []
    variants = set(config.get("variants", []))
    missing_variants = sorted(REQUIRED_VARIANTS - variants)
    if missing_variants:
        issues.append(f"Missing grouping variants: {', '.join(missing_variants)}")

    training = config.get("training", {})
    validation = config.get("validation", {})
    evaluation = config.get("evaluation", {})
    train_seeds = list(training.get("seeds", []))
    val_seeds = list(validation.get("seeds", []))
    eval_seeds = list(evaluation.get("seeds", []))
    if len(train_seeds) != 2:
        issues.append("Initial comparison requires exactly 2 training seeds per variant")
    if training.get("seeds_per_variant") != 2:
        issues.append("training.seeds_per_variant must explicitly equal 2")
    if len(set(train_seeds)) != len(train_seeds) or len(set(val_seeds)) != len(val_seeds) or len(set(eval_seeds)) != len(eval_seeds):
        issues.append("Seed lists must not contain duplicates")
    if (set(train_seeds) & set(val_seeds) or set(train_seeds) & set(eval_seeds)
            or set(val_seeds) & set(eval_seeds)):
        issues.append("Training, validation, and evaluation seeds must be pairwise disjoint")
    if config.get("same_training_scenarios_for_all_variants") is not True:
        issues.append("Declare identical training scenarios across every grouping variant")
    if not training.get("scenarios"):
        issues.append("At least one frozen training scenario definition is required")
    train_towns = set(training.get("towns", []))
    eval_towns = set(evaluation.get("unseen_towns", []))
    if not train_towns or not eval_towns:
        issues.append("Training towns and explicit unseen evaluation towns are required")
    overlap = sorted(train_towns & eval_towns)
    if overlap:
        issues.append(f"Evaluation towns must be unseen; overlap: {', '.join(overlap)}")
    if int(config.get("group_size", {}).get("k", 0)) != 2:
        issues.append("Group-size policy must preserve the frozen k=2 contract")
    if config.get("group_size", {}).get("policy") != "fixed_max_slots_with_padding_when_short":
        issues.append("Declare fixed maximum k=2 with existing padding for undersized groups")
    if config.get("group_size", {}).get("effective_size_analysis") != "primary_comparison_stratified_by_matched_selected_count":
        issues.append("Declare matched-selected-count analysis because fixed-radius filtering can create smaller realized groups")
    if float(config.get("group_size", {}).get("fixed_radius_m", 0.0)) <= 0:
        issues.append("Fixed-radius baseline requires a positive radius")
    elif float(config.get("group_size", {}).get("fixed_radius_m", 0.0)) >= float(config.get("group_size", {}).get("candidate_communication_range_m", 0.0)):
        issues.append("Fixed-radius selection threshold must be below candidate communication range")
    if config.get("checkpoint_selection_rule") != CHECKPOINT_RULE:
        issues.append(f"Checkpoint selection rule must be fixed to {CHECKPOINT_RULE}")
    retry = config.get("failure_policy", {})
    if int(retry.get("max_retries", -1)) < 0 or retry.get("exclude_after_retries") is not True:
        issues.append("Declare a bounded retry count and exclusion of episodes still failed/incomplete")

    algorithms = config.get("algorithm_reproductions", {})
    inaccurate = []
    for algorithm in sorted(REQUIRED_REPRODUCTIONS):
        status = algorithms.get(algorithm, {})
        if status.get("implementation") not in ("available_highway_only", "carla_adapter_added"):
            inaccurate.append(f"{algorithm}: report implementation as available_highway_only or carla_adapter_added")
        problem = reproduction_problem(algorithm, status, root)
        if problem is not None:
            inaccurate.append(f"{algorithm}: {problem}")
        if status.get("required_for_project") is not True:
            inaccurate.append(f"{algorithm}: required_for_project status is missing")
    issues.extend(inaccurate)
    if REQUIRED_REPRODUCTIONS - set(algorithms):
        issues.append("Algorithm reproduction status must explicitly cover VDN, QMIX, and MAPPO")
    declared_runner_towns = set(config.get("runner_supported_towns", []))
    runner_towns = SUPPORTED_RUNNER_TOWNS & declared_runner_towns
    missing_runner_towns = sorted((train_towns | eval_towns) - runner_towns)
    if missing_runner_towns:
        issues.append("Runner does not declare support for configured towns: " + ", ".join(missing_runner_towns))

    outputs = config.get("outputs", {})
    output_paths = [outputs.get(key) for key in ("root", "checkpoint", "provenance", "trace")]
    if any(not isinstance(value, str) or not value for value in output_paths):
        issues.append("All output paths (root/checkpoint/provenance/trace) must be explicit")
    elif len(set(output_paths)) != len(output_paths):
        issues.append("Output root/checkpoint/provenance/trace paths must be distinct")
    existing = [str(root / value) for value in output_paths if isinstance(value, str) and (root / value).exists()]
    if existing:
        issues.append("Training outputs already exist; choose a new unique output directory: " + ", ".join(existing))

    return {
        "status": "GO" if not issues else "NO_GO",
        "issues": issues,
        "requirements": {
            "variants": sorted(variants), "training_seed_count": len(train_seeds),
            "training_towns": sorted(train_towns), "evaluation_towns": sorted(eval_towns),
            "selection_k": config.get("group_size", {}).get("k"),
            "checkpoint_selection_rule": config.get("checkpoint_selection_rule"),
            "carla_reproduction_status": algorithms,
            "runner_supported_towns": sorted(runner_towns),
            "output_paths_are_new": not existing,
        },
        "carla_launched": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CARLA-free grouping/MARL readiness check")
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    report = check_readiness(config, repo_root=args.repo_root)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
