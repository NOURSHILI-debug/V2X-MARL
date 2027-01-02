"""Train one existing VDN/QMIX/MAPPO learner in CARLA; dry-run is CARLA-free.

Training, validation and Town03 evaluation use separate seeds. Validation picks
one checkpoint for every training seed, and each of them is evaluated, so
differences between seeds stay visible. This script never runs the held-out
towns: use the paired runner after the protocol is frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.towns import validate_town
from marl.carla_adapter import CarlaMARLAdapter, inactive_agents
from scripts.milestone9.config import LearnedSelectorConfig, stable_seed
from scripts.milestone9.logging import atomic_write_json
from scripts.milestone9.protocol import RUNTIME_SOURCES, content_sha256

SELECTION_MODES = ("nearest_k", "fixed_radius_k", "random_k", "learned_k")
# Failed evaluation episodes in a row after which CARLA is assumed to have stopped.
MAX_CONSECUTIVE_FAILURES = 3
TEAM_REWARD_CHECKPOINT_RULE = "highest_mean_team_reward_on_complete_validation_episodes"
ROUTE_PROGRESS_CHECKPOINT_RULE = "highest_mean_route_progress_then_team_success_on_complete_validation_episodes"
CHECKPOINT_SELECTION_RULES = {
    TEAM_REWARD_CHECKPOINT_RULE: ("validation_mean", ()),
    ROUTE_PROGRESS_CHECKPOINT_RULE: (
        "validation_route_progress",
        (("validation_team_success", 1.0),
         ("validation_collision_rate", -1.0),
         ("validation_timeout_rate", -1.0)),
    ),
}


class RunStopped(RuntimeError):
    """The run cannot continue now, but it can be resumed later."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def validate_training_config(
    config: dict, *, repo_root: str | Path = ".", resume: bool = False
) -> dict:
    algorithm = config.get("algorithm")
    if algorithm not in {"vdn", "qmix", "mappo"}:
        raise ValueError("algorithm must be vdn, qmix, or mappo")
    validate_town(config.get("town"))
    if config["town"] != "Town03":
        raise ValueError("training/checkpoint-selection town is fixed to Town03")
    # Observation dims are profile-dependent: 56 (baseline) or 60 (road profile).
    # Do not assert fixed dims here; let the adapter/env enforce contracts.
    if config.get("n_agents") != 4 or config.get("n_actions") != 6:
        raise ValueError("CARLA MARL contract must remain 4 agents, 6 actions")
    # state_dim is derived from n_agents * obs_dim; enforce minimum that it > 0.
    raw_state_dim = config.get("state_dim")
    if raw_state_dim is not None and int(raw_state_dim) < 1:
        raise ValueError("state_dim must be positive when specified")
    train = config.get("training_seeds", [])
    validation = config.get("validation_seeds", [])
    evaluation = config.get("evaluation_seeds", [])
    town03_evaluation = config.get("town03_evaluation_seeds", [])
    minimum_training_seeds = int(config.get("minimum_training_seeds", 2))
    if minimum_training_seeds < 1 or len(train) < minimum_training_seeds or len(set(train)) != len(train):
        raise ValueError(f"at least {minimum_training_seeds} distinct training seeds are required")
    if set(train) & set(validation) or set(train) & set(evaluation) or set(validation) & set(evaluation):
        raise ValueError("training, validation, and evaluation seeds must be disjoint")
    if town03_evaluation:
        if (set(train) & set(town03_evaluation) or set(validation) & set(town03_evaluation)
                or set(evaluation) & set(town03_evaluation)):
            raise ValueError("Town03 evaluation seeds must be disjoint from all other seed partitions")
    if set(config.get("evaluation_towns", [])) != {"Town04", "Town05"}:
        raise ValueError("evaluation towns must be held-out Town04 and Town05")
    eval_scenarios_per_town = config.get("evaluation_scenarios_per_town")
    if eval_scenarios_per_town is not None and len(evaluation) != int(eval_scenarios_per_town):
        raise ValueError("evaluation seed count must match evaluation_scenarios_per_town")
    selection_mode = config.get("selection_mode")
    if selection_mode not in SELECTION_MODES or config.get("selection_k") != 2:
        raise ValueError(f"selection_mode must be one of {SELECTION_MODES} with selection_k=2")
    if selection_mode != "nearest_k" and config.get("grouping_study") is not True:
        raise ValueError(
            "MARL reproduction protocol fixes the existing nearest_k, k=2 observation treatment; "
            "training one policy per selector is a separate study and needs grouping_study=true"
        )
    if selection_mode == "learned_k":
        LearnedSelectorConfig(**config.get("learned_selector", {})).validate(required=True)
    if float(config.get("selection_radius_m", 25.0)) != 25.0:
        raise ValueError("selection_radius_m must be 25.0")
    if config.get("run_heldout_evaluation"):
        raise ValueError(
            "training never evaluates held-out towns; use scripts.milestone9.study "
            "and the paired runner after the protocol is frozen"
        )
    interval = config.get("checkpoint_interval_steps")
    if interval is not None and (isinstance(interval, bool) or not isinstance(interval, int) or interval < 1):
        raise ValueError("checkpoint_interval_steps must be a positive integer")
    if not 0.0 < float(config.get("minimum_validation_complete_fraction", 1.0)) <= 1.0:
        raise ValueError("minimum_validation_complete_fraction must be in (0, 1]")
    if config.get("spawn_mode", "cluster") != "cluster":
        raise ValueError("scenario spawn_mode must be cluster")
    if float(config.get("spawn_cluster_max_distance_m", 45.0)) != 45.0:
        raise ValueError("scenario spawn_cluster_max_distance_m must be 45.0")
    if config.get("checkpoint_selection_rule") not in CHECKPOINT_SELECTION_RULES:
        raise ValueError("checkpoint selection rule is not the declared complete-episode validation rule")
    total_steps = config.get("total_steps")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    if algorithm in {"vdn", "qmix"}:
        if config.get("warmup", total_steps) >= total_steps:
            raise ValueError("warmup must be below total_steps so the learner performs updates")
        if config.get("batch_size", 0) < 1:
            raise ValueError("batch_size must be positive")
    if algorithm == "mappo" and config.get("rollout_steps", total_steps + 1) > total_steps:
        raise ValueError("rollout_steps must not exceed total_steps in the bounded run")
    output = Path(repo_root) / config.get("output_dir", "")
    if not config.get("output_dir"):
        raise ValueError("output_dir must be explicit")
    if resume and not (output / "run_state.json").is_file():
        raise ValueError(f"nothing to resume in {output}")
    if not resume and output.exists():
        raise ValueError(
            f"output_dir must not already exist: {output}. "
            "Use --resume to continue an interrupted run."
        )
    obs_dim = int(config.get("obs_dim", 56))
    n_actions = int(config.get("n_actions", 6))
    n_agents = int(config.get("n_agents", 4))
    state_dim = int(config.get("state_dim", n_agents * obs_dim))
    return {"algorithm": algorithm, "town": config["town"], "training_seeds": train,
            "validation_seeds": validation, "evaluation_towns": config["evaluation_towns"],
            "observation_dim": obs_dim, "action_count": n_actions,
            "central_state_dim": state_dim if algorithm in {"qmix", "mappo"} else None,
            "town03_evaluation_seeds": town03_evaluation,
            "heldout_towns_evaluated_by_training": False,
            "selection_mode": selection_mode,
            "evaluation_scenarios_per_town": len(evaluation),
            "total_steps_per_training_seed": total_steps,
            "checkpoint_selection_rule": config["checkpoint_selection_rule"],
            "output_dir": str(output), "carla_launched": False,
            "obs_profile": config.get("obs_profile", "baseline")}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_finite(values) -> float | None:
    finite = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            finite.append(number)
    return float(np.mean(finite)) if finite else None


def _scenario_signature(env, reset_info):
    """Stable controlled-route signature for matching the same town/seed.

    CARLA actor IDs are excluded because IDs can change between environment
    creations; positions, destinations and route geometry are the match key.
    """
    def xyz(value):
        if value is None:
            return None
        return [round(float(getattr(value, axis)), 3) for axis in ("x", "y", "z")]

    agents = {}
    for agent_id in env.agents:
        vehicle = env.vehicles.get(agent_id)
        transform = vehicle.get_transform() if vehicle is not None else None
        goal = env.goal.get(agent_id)
        route = env.route.get(agent_id) or []
        agents[agent_id] = {
            "start": xyz(getattr(transform, "location", None)),
            "destination": xyz(goal),
            "route": [xyz(getattr(getattr(point, "transform", None), "location", None))
                      for point in route],
        }
    signature = {
        "seed": int(reset_info.get("seed")),
        "town": str(reset_info.get("town")),
        "spawn_mode": reset_info.get("spawn_mode"),
        "spawn_cluster_max_distance": reset_info.get("spawn_cluster_max_distance"),
        "route_applied": reset_info.get("route_applied"),
        "agents": agents,
    }
    canonical = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return signature, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _episode_seeds(*parts) -> dict:
    """Return selection and V2X seeds that depend only on the episode's identity.

    The algorithm and checkpoint are deliberately left out, so every policy
    meets the same random selections and channel in the same episode.
    """
    return {
        "selection_seed": stable_seed("carla_marl", *parts, "selection"),
        "v2x_seed": stable_seed("carla_marl", *parts, "v2x"),
    }


def _reset(env, *, seed, town, seeds):
    observations, reset_info = env.reset(seed=int(seed), town=town, **seeds)
    if reset_info.get("route_applied") is not True:
        raise RuntimeError("route_applied was false during reset")
    return observations, reset_info


def _team_outcome(final_info, agent_ids, *, truncated) -> dict:
    """Return episode-level driving results from the last step's info."""
    per_agent = final_info.get("per_agent", {}) or {}
    agents = [per_agent.get(agent) or {} for agent in agent_ids]
    at_goal = sum(bool(agent.get("goal_reached")) for agent in agents) / len(agent_ids)
    progress = [agent.get("route_progress") for agent in agents]
    collision = bool(final_info.get("collision", False)) or any(
        bool(agent.get("collision")) for agent in agents)
    off_road = bool(final_info.get("off_road", False)) or any(
        bool(agent.get("off_road")) for agent in agents)
    stuck = bool(final_info.get("stuck", False)) or any(
        bool(agent.get("stuck")) or agent.get("stop_reason") == "stuck" for agent in agents)
    timeout = bool(truncated)
    success = bool(final_info.get("success", False))
    outcome = (
        "success" if success
        else "collision" if collision
        else "off_road" if off_road
        else "stuck" if stuck
        else "timeout" if timeout
        else "other"
    )
    return {
        "team_success": success,
        # Historical column name. It has always meant "share of agents that
        # reached their goal"; use route_progress for distance covered.
        "route_completion_fraction": float(at_goal),
        "agent_goal_fraction": float(at_goal),
        "route_progress": None if None in progress else float(np.mean(progress)),
        "collision": collision,
        "timeout": timeout,
        "outcome": outcome,
    }


def _evaluate_episode(learner, env, adapter, seed, algorithm, town, *,
                      phase="evaluation", **identifiers) -> dict:
    """Run one greedy episode. Simulator errors propagate to the caller."""
    from marl.checkpoints import greedy_actions

    observations, reset_info = _reset(
        env, seed=seed, town=town, seeds=_episode_seeds("evaluation", town, int(seed)))
    signature, signature_sha256 = _scenario_signature(env, reset_info)
    current = adapter.pack(observations, env.action_masks(), inactive_agents=inactive_agents(env))
    audit = _RewardAudit(phase, adapter.agent_ids, **identifiers, seed=int(seed), town=town)
    evidence = _count_selection_evidence(())
    total, steps = 0.0, 0
    terminated = truncated = off_road = stuck = False
    info = {}
    while steps < env.max_steps and not (terminated or truncated):
        for key, value in _count_selection_evidence(
                getattr(env, "_last_selection", {}).values()).items():
            evidence[key] += value
        actions = greedy_actions(algorithm, learner, current.observations, current.action_masks)
        observations, _, term, trunc, info = env.step(adapter.action_dict(actions))
        audit.record(info, step=steps + 1)
        per_agent = [(info.get("per_agent", {}) or {}).get(agent) or {} for agent in adapter.agent_ids]
        off_road = off_road or any(bool(agent.get("off_road")) for agent in per_agent)
        stuck = stuck or any(bool(agent.get("stuck")) or agent.get("stop_reason") == "stuck"
                             for agent in per_agent)
        total += adapter.team_reward(info)
        steps += 1
        terminated, truncated = adapter.episode_flags(term, trunc)
        current = adapter.pack(observations, env.action_masks(), inactive_agents=inactive_agents(env))
    ended = terminated or truncated
    return {
        "seed": int(seed), "town": town,
        "scenario_signature": json.dumps(signature, sort_keys=True, separators=(",", ":")),
        "scenario_signature_sha256": signature_sha256,
        "status": "complete" if ended else "incomplete",
        "reason": None if ended else "horizon reached without shared team boundary",
        "team_reward_total": float(total), "steps": steps,
        **_team_outcome(info, adapter.agent_ids, truncated=truncated),
        "off_road": bool(off_road), "stuck": bool(stuck),
        "collision_severity": None, "collision_severity_recorded": False,
        **audit.episode_sums(), "step_rows": audit.step_rows, **evidence,
    }


def _evaluate_seeds(learner, env, adapter, seeds, algorithm, *, town="Town03",
                    max_retries=0, previous_rows=(), phase="evaluation", **identifiers):
    """Evaluate every seed, reusing rows that already completed.

    A row is only repeated when its episode could not be run, so the results
    themselves can never trigger a repeat.
    """
    finished = {row["seed"]: row for row in previous_rows if row["status"] == "complete"}
    rows, consecutive_failures = [], 0
    for seed in seeds:
        if int(seed) in finished:
            rows.append(finished[int(seed)])
            continue
        row = None
        for attempt in range(int(max_retries) + 1):
            try:
                row = _evaluate_episode(
                    learner, env, adapter, seed, algorithm, town,
                    phase=phase, **identifiers)
            except Exception as exc:
                row = {"seed": int(seed), "town": town, "status": "excluded",
                       "reason": f"{type(exc).__name__}: {exc}", "steps": 0,
                       "team_reward_total": None, "outcome": "excluded",
                       **_count_selection_evidence(())}
            row["retries"] = attempt
            if row["status"] != "excluded":
                break
        rows.append(row)
        consecutive_failures = consecutive_failures + 1 if row["status"] == "excluded" else 0
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            raise RunStopped(
                "interrupted",
                f"{consecutive_failures} evaluation episodes in a row failed, so CARLA may "
                f"have stopped (last error: {row['reason']})",
            )
    return rows


def _make_learner(config, device):
    from marl.vdn import VDN
    from marl.qmix import QMIX
    from marl.mappo import MAPPO
    obs_dim = int(config.get("obs_dim", 56))
    n_actions = int(config.get("n_actions", 6))
    state_dim = int(config.get("state_dim", 0))  # 0 means "derived: n_agents * obs_dim"
    n_agents = int(config.get("n_agents", 4))
    common = dict(n_agents=n_agents, obs_dim=obs_dim, n_actions=n_actions)
    if config["algorithm"] == "vdn":
        learner = VDN(**common, lr=config["learning_rate"], gamma=config["gamma"],
                      tau=config["tau"], hidden=config["hidden_dim"], seed=config["seed"], device=device)
    elif config["algorithm"] == "qmix":
        # QMIX needs explicit state_dim; fall back to n_agents * obs_dim if not set.
        qs = state_dim if state_dim > 0 else n_agents * obs_dim
        learner = QMIX(**common, state_dim=qs, learning_rate=config["learning_rate"],
                       gamma=config["gamma"], tau=config["tau"], hidden_dim=config["hidden_dim"],
                       mixing_dim=config["mixing_dim"], hypernet_dim=config["hypernet_dim"], seed=config["seed"], device=device)
    else:
        # MAPPO and other algorithms: derive state_dim from dims if not explicitly set.
        qs = state_dim if state_dim > 0 else n_agents * obs_dim
        learner = MAPPO(**common, state_dim=qs, learning_rate=config["learning_rate"],
                        gamma=config["gamma"], gae_lambda=config["gae_lambda"],
                        clip_ratio=config["clip_ratio"], entropy_coef=config["entropy_coef"],
                        value_coef=config["value_coef"], hidden_dim=config["hidden_dim"],
                        ppo_epochs=config["ppo_epochs"], minibatch_size=config["minibatch_size"],
                        seed=config["seed"], device=device)
    return learner


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


REWARD_TERM_FIELDS = (
    "progress", "collision", "safety", "comfort", "goal", "idle",
    "off_road_terminal", "stuck_terminal", "team_collision",
)
REWARD_TERM_COLUMNS = [f"reward_term_{name}" for name in REWARD_TERM_FIELDS] + ["reward_terms_sum"]
STEP_FIELDS = [
    "phase", "training_seed", "checkpoint_training_seed", "checkpoint_total_steps",
    "scenario_seed", "seed", "town", "step", "total_steps", "agent_id",
    "team_reward", "reward_terms", "a_long", "jerk", "speed", "stuck", "off_road",
]


def _audit_float(value):
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("reward audit value must be finite")
    return number


def _merge_step_rows(existing, new_rows, key_fields):
    keys = {tuple(row.get(key) for key in key_fields) for row in new_rows}
    return [row for row in existing if tuple(row.get(key) for key in key_fields) not in keys] + list(new_rows)


def _split_step_rows(rows):
    step_rows, episode_rows = [], []
    for row in rows:
        step_rows.extend(row.pop("step_rows", ()))
        episode_rows.append(row)
    return episode_rows, step_rows


class _RewardAudit:
    """Per-step reward diagnostics and per-term episode sums, logging only."""

    def __init__(self, phase, agent_ids, **identifiers):
        self.phase = phase
        self.agent_ids = tuple(agent_ids)
        self.identifiers = identifiers
        self.step_rows = []
        self.terms = {name: 0.0 for name in REWARD_TERM_FIELDS}

    def record(self, info, *, step, total_steps=None):
        team_reward = _audit_float(info.get("team_reward"))
        if team_reward is None:
            raise ValueError("step info must contain team_reward")
        per_agent = info.get("per_agent") or {}
        for agent_id in self.agent_ids:
            details = per_agent.get(agent_id) or {}
            agent_terms = details.get("reward_terms") or {}
            for name, value in agent_terms.items():
                self.terms[name] = self.terms.get(name, 0.0) + _audit_float(value)
            self.step_rows.append({
                "phase": self.phase, **self.identifiers,
                "step": int(step), "total_steps": total_steps,
                "agent_id": agent_id, "team_reward": team_reward,
                "reward_terms": json.dumps(
                    {name: _audit_float(value) for name, value in sorted(agent_terms.items())},
                    sort_keys=True),
                "a_long": _audit_float(details.get("a_long")),
                "jerk": _audit_float(details.get("jerk")),
                "speed": _audit_float(details.get("speed")),
                "stuck": bool(details.get("stuck") or details.get("stop_reason") == "stuck"),
                "off_road": bool(details.get("off_road")),
            })
        if info.get("collision"):
            self.terms["team_collision"] += _audit_float(
                info.get("team_collision_weight", -10.0))

    def episode_sums(self):
        return {
            **{f"reward_term_{name}": self.terms.get(name, 0.0)
               for name in REWARD_TERM_FIELDS},
            "reward_terms_sum": json.dumps(
                {name: float(value) for name, value in sorted(self.terms.items()) if value},
                sort_keys=True),
        }


def _environment_kwargs(config, v2x_cfg):
    """Return the explicitly configured M9 environment settings for a MARL run."""
    return {
        "town": config["town"],
        "n_agents": int(config["n_agents"]),
        "seed": int(config["seed"]),
        "selection_mode": config.get("selection_mode", "nearest_k"),
        "selection_k": int(config.get("selection_k", 2)),
        "candidate_source": config.get("candidate_source", "v2x"),
        "selection_radius_m": float(config.get("selection_radius_m", 25.0)),
        "v2x_config": v2x_cfg,
        "v2x_seed": int(config["seed"]),
        "v2x_broadcasters": config.get("v2x_broadcasters", "cavs_and_background"),
        "max_steps": int(config["max_steps"]),
        "spawn_mode": config.get("spawn_mode", "cluster"),
        "spawn_cluster_max_distance": float(config.get("spawn_cluster_max_distance_m", 45.0)),
        "traffic_density": int(config.get("traffic_density", 0)),
        "traffic_exclusion_radius_m": float(config.get("traffic_exclusion_radius_m", 15.0)),
        "obs_profile": config.get("obs_profile", "baseline"),
    }


def _count_selection_evidence(selections):
    """Count actual candidate-pool and selected group sizes for one decision."""
    evidence = {
        "candidate_decisions": 0,
        "candidate_pool_available_steps": 0,
        "candidate_pool_size_0": 0,
        "candidate_pool_size_1": 0,
        "candidate_pool_size_2": 0,
        "candidate_pool_size_3_plus": 0,
        "group_size_0": 0,
        "group_size_1": 0,
        "group_size_2": 0,
    }
    for selected in selections:
        if selected is None:
            continue
        pool_size = max(0, int(selected.pool_size))
        selected_count = int(selected.selected_count)
        evidence["candidate_decisions"] += 1
        evidence["candidate_pool_available_steps"] += int(pool_size > 0)
        pool_key = (f"candidate_pool_size_{pool_size}" if pool_size < 3
                    else "candidate_pool_size_3_plus")
        evidence[pool_key] += 1
        group_key = f"group_size_{selected_count}"
        if group_key in evidence:
            evidence[group_key] += 1
    return evidence


def _code_provenance(repo_root: Path) -> dict:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, check=True,
            capture_output=True, text=True,
        ).stdout.strip())
    except Exception:
        revision, dirty = None, None
    source_paths = ("scripts/train_carla_marl.py", "marl/buffers.py", *RUNTIME_SOURCES)
    return {
        "git_revision": revision,
        "working_tree_dirty": dirty,
        # Line endings are normalized, so hashes match between computers.
        "source_sha256": {
            rel: content_sha256(repo_root / rel) for rel in source_paths
            if (repo_root / rel).is_file()
        },
    }


TRAINING_FIELDS = [
    "algorithm", "training_seed", "episode", "scenario_seed", "total_steps",
    "steps", "status", "team_reward_total", "team_success", "route_completion_fraction",
    "agent_goal_fraction", "route_progress", "collision", "timeout", "outcome",
    "retries", "updates", "exclusion_reason", *REWARD_TERM_COLUMNS,
    "candidate_decisions", "candidate_pool_available_steps",
    "candidate_pool_size_0", "candidate_pool_size_1", "candidate_pool_size_2",
    "candidate_pool_size_3_plus", "group_size_0", "group_size_1", "group_size_2",
]
EVALUATION_FIELDS = [
    "algorithm", "checkpoint_training_seed", "checkpoint_total_steps", "selected_checkpoint",
    "seed", "town", "status", "reason", "retries", "steps", "team_reward_total",
    "team_success", "route_completion_fraction", "agent_goal_fraction", "route_progress",
    "collision", "collision_severity", "collision_severity_recorded", "off_road", "stuck",
    "timeout", "outcome", "scenario_signature", "scenario_signature_sha256",
    *REWARD_TERM_COLUMNS,
    "candidate_decisions", "candidate_pool_available_steps",
    "candidate_pool_size_0", "candidate_pool_size_1", "candidate_pool_size_2",
    "candidate_pool_size_3_plus", "group_size_0", "group_size_1", "group_size_2",
]


def _checkpoint_score(item, rule: str):
    metric, tie_breakers = CHECKPOINT_SELECTION_RULES[rule]
    primary = item.get(metric)
    if primary is None:
        return None
    values = [float(primary)]
    for field, direction in tie_breakers:
        value = item.get(field)
        values.append((0.0 if value is None else float(value)) * direction)
    values.append(-float(item["total_steps"]))
    return tuple(values)


def select_checkpoints(
    checkpoints, *, required_complete: int,
    rule: str = TEAM_REWARD_CHECKPOINT_RULE,
) -> dict:
    """Return the best eligible checkpoint of each training seed.

    Only validation results are used. A checkpoint needs enough completed
    validation episodes; otherwise one lucky episode could win. Ties go to the
    earlier checkpoint.
    """
    selected: dict = {}
    for item in checkpoints:
        if item["validation_complete_count"] < required_complete:
            continue
        candidate = _checkpoint_score(item, rule)
        if candidate is None:
            continue
        best = selected.get(item["training_seed"])
        if best is None or candidate > _checkpoint_score(best, rule):
            selected[item["training_seed"]] = item
    return selected


class _TrainingRun:
    """One training run and the files it writes."""

    def __init__(self, config, output: Path, record: dict, env, device: str):
        self.config, self.output, self.record = config, output, record
        self.env, self.device = env, device
        self.algorithm = config["algorithm"]
        self.adapter = CarlaMARLAdapter(
            list(env.agents),
            obs_dim=int(getattr(env, "obs_dim", 56)),
            n_actions=int(getattr(env, "n_actions", 6)),
        )

    # -- saving ------------------------------------------------------------
    def save(self) -> None:
        """Save the tables, then the state that a resumed run starts from."""
        record = self.record
        _write_csv(self.output / "training_metrics.csv", record["episodes"], TRAINING_FIELDS)
        _write_csv(self.output / "validation_metrics.csv", record["validation_rows"], EVALUATION_FIELDS)
        if record["town03_evaluation"]:
            _write_csv(self.output / "town03_evaluation.csv",
                       record["town03_evaluation"], EVALUATION_FIELDS)
        _write_csv(self.output / "training_steps.csv", record["training_step_rows"], STEP_FIELDS)
        _write_csv(self.output / "validation_steps.csv", record["validation_step_rows"], STEP_FIELDS)
        _write_csv(self.output / "town03_evaluation_steps.csv",
                   record["town03_evaluation_step_rows"], STEP_FIELDS)
        atomic_write_json(self.output / "run_state.json", record)

    def checkpoint_path(self, item) -> Path:
        return self.output / Path(item["path"]).name

    # -- checkpoints and validation ------------------------------------------
    def _validate(self, item) -> None:
        """Validate a saved checkpoint, filling in any episodes that failed to run."""
        from marl.checkpoints import load_learner_checkpoint

        key = (item["training_seed"], item["total_steps"])
        previous, others = [], []
        for row in self.record["validation_rows"]:
            row_key = (row["checkpoint_training_seed"], row["checkpoint_total_steps"])
            (previous if row_key == key else others).append(row)
        learner = load_learner_checkpoint(
            self.algorithm, self.checkpoint_path(item), device=self.device)
        item["load_test_passed"] = True
        rows = _evaluate_seeds(
            learner, self.env, self.adapter, self.config["validation_seeds"], self.algorithm,
            max_retries=self.config["max_episode_retries"], previous_rows=previous,
            phase="validation", checkpoint_training_seed=key[0], checkpoint_total_steps=key[1])
        rows, new_step_rows = _split_step_rows(rows)
        self.record["validation_step_rows"] = _merge_step_rows(
            self.record["validation_step_rows"], new_step_rows,
            ("phase", "checkpoint_training_seed", "checkpoint_total_steps", "seed", "town"))
        complete = [row for row in rows if row["status"] == "complete"]
        item["validation_mean"] = _mean_finite(
            row.get("team_reward_total") for row in complete)
        item["validation_route_progress"] = _mean_finite(
            row.get("route_progress") for row in complete)
        item["validation_team_success"] = _mean_finite(
            row.get("team_success") for row in complete)
        item["validation_collision_rate"] = _mean_finite(
            row.get("collision") for row in complete)
        item["validation_timeout_rate"] = _mean_finite(
            row.get("timeout") for row in complete)
        item["validation_complete_count"] = len(complete)
        self.record["validation_rows"] = others + [
            {**row, "algorithm": self.algorithm, "checkpoint_training_seed": key[0],
             "checkpoint_total_steps": key[1], "selected_checkpoint": False}
            for row in rows]

    def validate_pending(self) -> None:
        """Validate every checkpoint whose validation is missing or unfinished."""
        for item in self.record["checkpoints"]:
            if item["validation_complete_count"] < len(self.config["validation_seeds"]):
                self._validate(item)
                self.save()

    def _save_checkpoint(self, learner, train_seed: int, total_steps: int, *, final: bool) -> None:
        """Save a checkpoint without validating it.

        Validation happens after the training seed is recorded as finished. If
        CARLA then stops, only validation is repeated, not hours of training.
        """
        suffix = "" if final else f"_step{total_steps}"
        path = self.output / f"{self.algorithm}_seed{train_seed}{suffix}.pt"
        learner.save(path)
        self.record["checkpoints"].append({
            "path": str(path), "sha256": _hash(path), "training_seed": int(train_seed),
            "total_steps": int(total_steps), "final": bool(final), "validation_mean": None,
            "validation_route_progress": None, "validation_team_success": None,
            "validation_collision_rate": None, "validation_timeout_rate": None,
            "validation_complete_count": 0, "load_test_passed": False})

    # -- training ------------------------------------------------------------
    def _make_buffer(self):
        config = self.config
        obs_dim = int(config.get("obs_dim", 56))
        n_actions = int(config.get("n_actions", 6))
        n_agents = int(config.get("n_agents", 4))
        state_dim = int(config.get("state_dim", n_agents * obs_dim))
        if self.algorithm == "vdn":
            from marl.buffers import ReplayBuffer
            return ReplayBuffer(config["replay_capacity"], 4, obs_dim, n_actions)
        if self.algorithm == "qmix":
            from marl.qmix import QMIXReplayBuffer
            return QMIXReplayBuffer(
                config["replay_capacity"], n_agents, obs_dim, state_dim, n_actions
            )
        from marl.mappo import RolloutBuffer
        return RolloutBuffer(config["rollout_steps"] * 4, n_agents, obs_dim, state_dim, n_actions)

    def _act(self, learner, current, total_steps):
        """Return exploratory training actions and MAPPO's log-probs and value."""
        if self.algorithm == "mappo":
            return learner.act_with_info(current.observations, current.action_masks, current.state)
        config = self.config
        decay_steps = max(1, int(config["epsilon_fraction"] * config["total_steps"]))
        epsilon = max(float(config["epsilon_end"]), 1.0 - min(1.0, total_steps / decay_steps))
        return learner.act(current.observations, current.action_masks, epsilon=epsilon), None, None

    def _learn(self, learner, buffer, current, acted, reward, target, terminated, truncated) -> int:
        """Store one transition, update if it is time, and return the update count."""
        config = self.config
        actions, log_probs, value = acted
        if self.algorithm == "mappo":
            buffer.add(current.observations, current.state, actions, log_probs, value, reward,
                       current.action_masks, terminated, truncated, target.state)
            if len(buffer) < config["rollout_steps"]:
                return 0
            learner.update(buffer)
            buffer.reset()
            return 1
        if self.algorithm == "vdn":
            buffer.add(current.observations, actions, reward, target.observations,
                       terminated, target.action_masks, current.action_masks)
        else:
            buffer.add(current.observations, current.state, actions, reward,
                       target.observations, target.state, terminated,
                       target.action_masks, current.action_masks)
        if len(buffer) < config["warmup"]:
            return 0
        learner.update(buffer.sample(config["batch_size"], self.device))
        return 1

    def _train_episode(self, learner, buffer, train_seed, episode, total_steps) -> dict:
        """Run one training episode and return its table row."""
        config, adapter, env = self.config, self.adapter, self.env
        scenario_seed = int(train_seed) * 100000 + episode
        row = {"algorithm": self.algorithm, "training_seed": int(train_seed), "episode": episode,
               "scenario_seed": scenario_seed, "total_steps": total_steps, "steps": 0,
               "status": "excluded", "team_reward_total": None, "updates": 0,
               "exclusion_reason": None}
        observations = None
        for attempt in range(int(config["max_episode_retries"]) + 1):
            row["retries"] = attempt
            try:
                observations, _ = _reset(
                    env, seed=scenario_seed, town="Town03",
                    seeds=_episode_seeds("training", int(train_seed), episode))
                break
            except Exception as exc:
                row["exclusion_reason"] = f"{type(exc).__name__}: {exc}"
        if observations is None:
            return row
        row["exclusion_reason"] = None

        current = adapter.pack(observations, env.action_masks(), inactive_agents=inactive_agents(env))
        audit = _RewardAudit("training", adapter.agent_ids, algorithm=self.algorithm,
                             training_seed=int(train_seed), scenario_seed=scenario_seed)
        evidence = _count_selection_evidence(())
        ep_return, steps = 0.0, 0
        terminated = truncated = False
        info, error = {}, None
        while total_steps < int(config["total_steps"]) and not (terminated or truncated):
            for key, value in _count_selection_evidence(
                    getattr(env, "_last_selection", {}).values()).items():
                evidence[key] += value
            acted = self._act(learner, current, total_steps)
            # Only simulator errors are tolerated. A learner error is a bug and
            # must stop the run, not be recorded as a failed episode.
            try:
                observations, _, term, trunc, step_info = env.step(adapter.action_dict(acted[0]))
                masks = env.action_masks()
                reward = adapter.team_reward(step_info)
                flags = adapter.episode_flags(term, trunc)
                following = adapter.pack(observations, masks, inactive_agents=inactive_agents(env))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
            info, (terminated, truncated) = step_info, flags
            audit.record(info, step=steps + 1, total_steps=total_steps + 1)
            target = adapter.transition_target(
                following, info, masks, truncated=truncated and not terminated)
            row["updates"] += self._learn(
                learner, buffer, current, acted, reward, target, terminated, truncated)
            current = following
            total_steps += 1
            steps += 1
            ep_return += reward
        if error is not None and self.algorithm == "mappo":
            buffer.mark_boundary()
        row.update({
            "total_steps": total_steps, "steps": steps, "team_reward_total": ep_return,
            "status": ("failed" if error else "complete" if terminated or truncated
                       else "incomplete_budget_end"),
            "exclusion_reason": error, **audit.episode_sums(), **evidence,
        })
        self.record["training_step_rows"] = _merge_step_rows(
            self.record["training_step_rows"], audit.step_rows,
            ("phase", "training_seed", "scenario_seed"))
        if info:
            row.update(_team_outcome(info, adapter.agent_ids, truncated=truncated))
        return row

    def train_seed(self, train_seed: int) -> None:
        """Train one independent policy and save its checkpoints."""
        import torch

        config = self.config
        random.seed(int(train_seed))
        np.random.seed(int(train_seed))
        torch.manual_seed(int(train_seed))
        learner = _make_learner(dict(config, seed=int(train_seed)), self.device)
        buffer = self._make_buffer()
        budget = int(config["total_steps"])
        interval = config.get("checkpoint_interval_steps")
        next_checkpoint = interval
        total_steps = episode = failures = updates = 0
        while total_steps < budget:
            row = self._train_episode(learner, buffer, train_seed, episode, total_steps)
            self.record["episodes"].append(row)
            _write_csv(self.output / "training_metrics.csv", self.record["episodes"], TRAINING_FIELDS)
            episode += 1
            total_steps = row["total_steps"]
            updates += row["updates"]
            print(f"[{self.algorithm} seed {train_seed}] episode {row['episode']} "
                  f"steps {total_steps}/{budget} {row['status']} "
                  f"return={row['team_reward_total']}", flush=True)
            if row["status"] in ("failed", "excluded"):
                failures += 1
                if failures > int(config.get("max_excluded_episodes_per_seed", 3)):
                    raise RunStopped(
                        "training_failed_exclusion_limit",
                        f"{failures} training episodes failed for seed {train_seed} "
                        f"(last error: {row['exclusion_reason']})")
            if interval and next_checkpoint <= total_steps < budget:
                self._save_checkpoint(learner, train_seed, total_steps, final=False)
                while next_checkpoint <= total_steps:
                    next_checkpoint += interval
        if self.algorithm == "mappo" and len(buffer):
            learner.update(buffer)
            buffer.reset()
            updates += 1
        self._save_checkpoint(learner, train_seed, total_steps, final=True)
        self.record["training_updates"] += updates
        self.record["completed_training_seeds"].append(int(train_seed))

    # -- selection and evaluation ----------------------------------------------
    def select(self) -> dict:
        """Choose one checkpoint per training seed from validation results only."""
        config, record = self.config, self.record
        self.validate_pending()
        required = int(np.ceil(len(config["validation_seeds"])
                               * float(config.get("minimum_validation_complete_fraction", 1.0))))
        selected = select_checkpoints(
            record["checkpoints"], required_complete=required,
            rule=config["checkpoint_selection_rule"])
        missing = [seed for seed in config["training_seeds"] if int(seed) not in selected]
        if missing:
            raise RunStopped(
                "validation_failed",
                f"no checkpoint of training seeds {missing} completed {required} validation episodes")
        record["selected_checkpoints_by_training_seed"] = {}
        for seed, item in selected.items():
            target = self.output / f"selected_{self.algorithm}_seed{seed}.pt"
            shutil.copy2(self.checkpoint_path(item), target)
            record["selected_checkpoints_by_training_seed"][str(seed)] = {
                **item, "source_path": item["path"], "path": str(target), "sha256": _hash(target)}
        for row in record["validation_rows"]:
            chosen = selected[row["checkpoint_training_seed"]]
            row["selected_checkpoint"] = row["checkpoint_total_steps"] == chosen["total_steps"]
        # The single best policy is kept for existing tools. It is not used to
        # estimate performance, because picking the best seed is optimistic.
        best = max(selected.values(), key=lambda item: (
            _checkpoint_score(item, config["checkpoint_selection_rule"]), -item["training_seed"]))
        frozen = self.output / f"selected_{self.algorithm}.pt"
        shutil.copy2(self.checkpoint_path(best), frozen)
        record.update({
            "selected_checkpoint": str(frozen),
            "selected_checkpoint_sha256": _hash(frozen),
            "selected_training_seed": best["training_seed"],
            "checkpoint_selection_rule": config["checkpoint_selection_rule"],
            "checkpoint_selection_required_complete": required,
            "checkpoint_selection_candidates": [
                {key: item.get(key) for key in (
                    "training_seed", "total_steps", "validation_mean",
                    "validation_route_progress", "validation_team_success",
                    "validation_collision_rate", "validation_timeout_rate",
                    "validation_complete_count")}
                | {"selected": selected[item["training_seed"]] is item}
                for item in record["checkpoints"]],
        })
        return selected

    def evaluate(self, selected: dict) -> None:
        """Evaluate every training seed's selected policy in Town03."""
        from marl.checkpoints import load_learner_checkpoint

        config, record = self.config, self.record
        seeds = config.get("town03_evaluation_seeds", [])
        for train_seed, item in selected.items():
            previous = [row for row in record["town03_evaluation"]
                        if row["checkpoint_training_seed"] == train_seed]
            others = [row for row in record["town03_evaluation"]
                      if row["checkpoint_training_seed"] != train_seed]
            learner = load_learner_checkpoint(
                self.algorithm, self.checkpoint_path(item), device=self.device)
            rows = _evaluate_seeds(
                learner, self.env, self.adapter, seeds, self.algorithm,
                max_retries=config["max_episode_retries"], previous_rows=previous,
                phase="evaluation", checkpoint_training_seed=train_seed,
                checkpoint_total_steps=item["total_steps"])
            rows, new_step_rows = _split_step_rows(rows)
            record["town03_evaluation_step_rows"] = _merge_step_rows(
                record["town03_evaluation_step_rows"], new_step_rows,
                ("phase", "checkpoint_training_seed", "checkpoint_total_steps", "seed", "town"))
            record["town03_evaluation"] = others + [
                {**row, "algorithm": self.algorithm, "checkpoint_training_seed": train_seed,
                 "checkpoint_total_steps": item["total_steps"], "selected_checkpoint": True}
                for row in rows]
            self.save()
        complete = sum(row["status"] == "complete" for row in record["town03_evaluation"])
        expected = len(seeds) * len(selected)
        record["town03_evaluation_complete_count"] = complete
        record["town03_evaluation_excluded_count"] = expected - complete
        record["status"] = (
            "training_validation_evaluation_complete" if expected and complete == expected
            else "town03_evaluation_incomplete")


def _new_record(config, output: Path, config_path: Path, provenance: dict) -> dict:
    return {
        "experiment_id": config.get("experiment_id", output.name),
        "config": config, "config_path": str(config_path), "config_sha256": _hash(config_path),
        "algorithm": config["algorithm"], "status": "running",
        "episodes": [], "validation_rows": [], "town03_evaluation": [],
        "training_step_rows": [], "validation_step_rows": [],
        "town03_evaluation_step_rows": [],
        # Always empty: training never runs the held-out towns.
        "heldout_evaluation": [],
        "checkpoints": [], "completed_training_seeds": [], "training_updates": 0,
        "resumes": [], "carla_reproduced": False, "provenance": provenance,
    }


def _resume_record(config, output: Path, provenance: dict) -> dict:
    """Load a saved run and move the unfinished training seed's files aside.

    Finished training seeds are kept exactly as they are. A seed that was
    interrupted starts again from its first step, because continuing halfway
    would need the simulator, replay buffer and random state to be restored.
    """
    record = json.loads((output / "run_state.json").read_text(encoding="utf-8"))
    if record["config"] != config:
        raise ValueError("cannot resume: the configuration is different from the saved run")
    saved, current = record["provenance"]["source_sha256"], provenance["source_sha256"]
    changed = sorted(path for path in set(saved) | set(current) if saved.get(path) != current.get(path))
    if changed:
        raise ValueError(f"cannot resume: code changed since the run started: {changed}")
    kept = set()
    for item in record["checkpoints"]:
        path = output / Path(item["path"]).name
        if not path.is_file() or _hash(path) != item["sha256"]:
            raise ValueError(f"cannot resume: checkpoint is missing or was modified: {path}")
        kept.add(path.name)
    parent = output / "interrupted"
    folder = parent / f"{sum(1 for _ in parent.iterdir()) + 1 if parent.exists() else 1:03d}"
    folder.mkdir(parents=True)
    for path in sorted(output.glob(f"{config['algorithm']}_seed*.pt")):
        if path.name not in kept:
            shutil.move(str(path), folder / path.name)
    for name in ("provenance.json", "training_metrics.csv", "validation_metrics.csv",
                 "training_steps.csv", "validation_steps.csv", "town03_evaluation_steps.csv"):
        if (output / name).is_file():
            shutil.copy2(output / name, folder / name)
    for name in ("training_step_rows", "validation_step_rows", "town03_evaluation_step_rows"):
        record.setdefault(name, [])
    record["resumes"].append({
        "resumed_utc": datetime.now(timezone.utc).isoformat(),
        "previous_status": record["status"],
        "previous_failure": record.pop("failure_reason", None),
        "set_aside": str(folder),
    })
    record["status"] = "running"
    return record


def _make_carla_env(config):
    from envs.carla_env import CarlaMultiAgentEnv
    from scripts.milestone9.config import Milestone9Config
    from scripts.milestone9.run_paired import build_v2x_config, load_verified_selector

    kwargs = _environment_kwargs(config, build_v2x_config(Milestone9Config()))
    if config["selection_mode"] == "learned_k":
        kwargs["learned_selector"], _ = load_verified_selector(
            LearnedSelectorConfig(**config["learned_selector"]))
    # Pass obs_profile and traffic params through; env default preserves backward compat.
    return CarlaMultiAgentEnv(**kwargs)


def _run(config, *, device="cpu", resume=False, make_env=_make_carla_env):
    """Train, select and evaluate. ``make_env`` lets tests use a fake simulator."""
    repo_root = Path(__file__).resolve().parents[1]
    output = Path(config["output_dir"])
    provenance = _code_provenance(repo_root)
    if resume:
        record = _resume_record(config, output, provenance)
    else:
        output.mkdir(parents=True, exist_ok=False)
        config_path = output / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        record = _new_record(config, output, config_path, provenance)
        atomic_write_json(output / "run_state.json", record)
    for name in ("training_step_rows", "validation_step_rows", "town03_evaluation_step_rows"):
        record.setdefault(name, [])
    # If a seed is interrupted, only this state is saved as resumable. The full
    # record, including the unfinished seed, still goes to provenance.json.
    resumable = None
    env = None
    try:
        env = make_env(config)
        run = _TrainingRun(config, output, record, env, device)
        for train_seed in config["training_seeds"]:
            if int(train_seed) in record["completed_training_seeds"]:
                continue
            resumable = json.dumps(record)
            run.train_seed(int(train_seed))
            resumable = None
            run.save()
            run.validate_pending()
        run.evaluate(run.select())
    except RunStopped as exc:
        record["status"] = exc.status
        record["failure_reason"] = str(exc)
        print(f"Run stopped: {exc}\nRestart CARLA if needed, then run the same command with --resume.")
    except Exception as exc:
        record["status"] = "failed"
        record["failure_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if env is not None:
            try:
                record["cleanup_diagnostics"] = env.close()
            except Exception as exc:
                record["cleanup_diagnostics"] = {
                    "cleanup_status": "failed", "isolation_verified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        record["completed_utc"] = datetime.now(timezone.utc).isoformat()
        record["carla_reproduced"] = bool(
            record.get("selected_checkpoint")
            and record.get("status") == "training_validation_evaluation_complete"
            and (record.get("cleanup_diagnostics") or {}).get("isolation_verified") is True
            and record.get("training_updates", 0) > 0
            and all(item.get("load_test_passed") for item in record["checkpoints"])
        )
        if record["status"] == "running":
            record["status"] = "interrupted"  # for example Ctrl+C
        if resumable is None:
            atomic_write_json(output / "run_state.json", record)
        else:
            state = json.loads(resumable)
            state.update({key: record[key] for key in ("status", "failure_reason") if key in record})
            atomic_write_json(output / "run_state.json", state)
        (output / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            from scripts.carla_marl_results import generate_experiment_report
            generate_experiment_report(output)
            record["results_summary_path"] = str(output / "results_summary.json")
        except Exception as exc:
            record["visualization_error"] = f"{type(exc).__name__}: {exc}"
        (output / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run. Finished training seeds are kept.")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    resolved = validate_training_config(config, resume=args.resume)
    if args.dry_run:
        print(json.dumps({"validation": resolved, "note": "dry-run only; no CARLA or learner instantiated"}, indent=2))
        return 0
    result = _run(config, device=args.device, resume=args.resume)
    print(json.dumps({"status": result["status"],
                      "carla_reproduced": result.get("carla_reproduced", False),
                      "experiment_id": result.get("experiment_id"),
                      "failure_reason": result.get("failure_reason"),
                      "selected_checkpoints": {
                          seed: item["path"] for seed, item in
                          result.get("selected_checkpoints_by_training_seed", {}).items()}}, indent=2))
    return 0 if result.get("carla_reproduced") else 1


if __name__ == "__main__":
    raise SystemExit(main())
