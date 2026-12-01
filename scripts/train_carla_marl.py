"""Train one existing VDN/QMIX/MAPPO learner in CARLA; dry-run is CARLA-free."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.towns import SUPPORTED_TOWNS, validate_town
from marl.carla_adapter import CarlaMARLAdapter


def validate_training_config(config: dict, *, repo_root: str | Path = ".") -> dict:
    algorithm = config.get("algorithm")
    if algorithm not in {"vdn", "qmix", "mappo"}:
        raise ValueError("algorithm must be vdn, qmix, or mappo")
    validate_town(config.get("town"))
    if config["town"] != "Town03":
        raise ValueError("training/checkpoint-selection town is fixed to Town03")
    if config.get("n_agents") != 4 or config.get("obs_dim") != 56 or config.get("n_actions") != 6:
        raise ValueError("CARLA MARL contract must remain 4 agents, 56 observations, 6 actions")
    if algorithm in {"qmix", "mappo"} and config.get("state_dim") != 224:
        raise ValueError("centralized learner state_dim must be 224")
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
    if config.get("selection_mode") != "nearest_k" or config.get("selection_k") != 2:
        raise ValueError("MARL reproduction protocol fixes the existing nearest_k, k=2 observation treatment")
    if config.get("spawn_mode", "cluster") != "cluster":
        raise ValueError("scenario spawn_mode must be cluster")
    if float(config.get("spawn_cluster_max_distance_m", 45.0)) != 45.0:
        raise ValueError("scenario spawn_cluster_max_distance_m must be 45.0")
    if config.get("checkpoint_selection_rule") != "highest_mean_team_reward_on_complete_validation_episodes":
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
    if not config.get("output_dir") or output.exists():
        raise ValueError(f"output_dir must be explicit and not already exist: {output}")
    return {"algorithm": algorithm, "town": config["town"], "training_seeds": train,
            "validation_seeds": validation, "evaluation_towns": config["evaluation_towns"],
            "observation_dim": 56, "action_count": 6,
            "central_state_dim": 224 if algorithm in {"qmix", "mappo"} else None,
            "town03_evaluation_seeds": town03_evaluation,
            "evaluation_scenarios_per_town": len(evaluation),
            "total_steps_per_training_seed": total_steps,
            "checkpoint_selection_rule": config["checkpoint_selection_rule"],
            "output_dir": str(output), "carla_launched": False}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _validate_checkpoint(learner, env, adapter, seeds, algorithm, *, town="Town03", max_retries=0):
    results = []
    for seed in seeds:
        reset_error = None
        observations = None
        retries = 0
        while retries <= int(max_retries):
            try:
                observations, reset_info = env.reset(seed=int(seed), town=town)
                if reset_info.get("route_applied") is not True:
                    raise RuntimeError("route_applied was false during validation reset")
                reset_error = None
                break
            except Exception as exc:
                reset_error = f"{type(exc).__name__}: {exc}"
                if retries >= int(max_retries):
                    break
                retries += 1
        if reset_error is not None:
            results.append({"seed": int(seed), "status": "excluded", "reason": reset_error,
                            "team_reward_total": None, "steps": 0, "town": town, "retries": retries,
                            "team_success": None, "route_completion_fraction": None,
                            "collision": None, "timeout": None, "outcome": "excluded",
                            "candidate_decisions": 0, "candidate_pool_available_steps": 0,
                            "candidate_pool_size_0": 0, "candidate_pool_size_1": 0,
                            "candidate_pool_size_2": 0, "candidate_pool_size_3_plus": 0,
                            "group_size_0": 0, "group_size_1": 0, "group_size_2": 0})
            continue
        scenario_signature, scenario_signature_sha256 = _scenario_signature(env, reset_info)
        current = adapter.pack(observations, env.action_masks())
        total = 0.0
        steps = 0
        ended = False
        final_info = {}
        any_collision = False
        any_off_road = False
        any_stuck = False
        collision_severity = None
        selection_evidence = _count_selection_evidence(())
        while steps < env.max_steps:
            step_evidence = _count_selection_evidence(
                getattr(env, "_last_selection", {}).values())
            for key, value in step_evidence.items():
                selection_evidence[key] += value
            if algorithm == "mappo":
                actions = learner.act(current.observations, current.action_masks, deterministic=True)
            else:
                actions = learner.act(current.observations, current.action_masks, epsilon=0.0)
            next_dict, _, terminated, truncated, info = env.step(adapter.action_dict(actions))
            final_info = info or {}
            step_agents = final_info.get("per_agent", {}) or {}
            any_collision = any_collision or bool(final_info.get("collision", False)) or any(
                bool((step_agents.get(agent) or {}).get("collision")) for agent in adapter.agent_ids)
            any_off_road = any_off_road or bool(final_info.get("off_road", False)) or any(
                bool((step_agents.get(agent) or {}).get("off_road")) for agent in adapter.agent_ids)
            any_stuck = any_stuck or bool(final_info.get("stuck", False)) or any(
                bool((step_agents.get(agent) or {}).get("stuck")) or
                (step_agents.get(agent) or {}).get("stop_reason") == "stuck"
                for agent in adapter.agent_ids)
            current = adapter.pack(next_dict, env.action_masks())
            total += adapter.team_reward(info)
            term, trunc = adapter.episode_flags(terminated, truncated)
            steps += 1
            if term or trunc:
                ended = True
                break
        per_agent = final_info.get("per_agent", {}) or {}
        completion = sum(bool((per_agent.get(agent) or {}).get("goal_reached"))
                         for agent in adapter.agent_ids) / len(adapter.agent_ids)
        collision = any_collision or bool(final_info.get("collision", False)) or any(
            bool((per_agent.get(agent) or {}).get("collision")) for agent in adapter.agent_ids
        )
        timeout = bool(trunc) or final_info.get("ending_reason") == "timeout"
        success = bool(final_info.get("success", False))
        outcome = "success" if success else "collision" if collision else "timeout" if timeout else "other"
        results.append({
            "seed": int(seed), "town": town,
            "scenario_signature": json.dumps(scenario_signature, sort_keys=True, separators=(",", ":")),
            "scenario_signature_sha256": scenario_signature_sha256,
            "status": "complete" if ended else "incomplete",
            "reason": None if ended else "horizon reached without shared team boundary",
            "team_reward_total": float(total), "steps": steps, "retries": retries,
            "team_success": success, "route_completion_fraction": float(completion),
            "collision": collision, "timeout": bool(timeout), "outcome": outcome,
            "off_road": bool(any_off_road), "stuck": bool(any_stuck),
            "collision_severity": collision_severity,
            "collision_severity_recorded": False,
            **selection_evidence,
        })
    return results


def _make_learner(config, device):
    from marl.vdn import VDN
    from marl.qmix import QMIX
    from marl.mappo import MAPPO
    common = dict(n_agents=4, obs_dim=56, n_actions=6)
    if config["algorithm"] == "vdn":
        learner = VDN(**common, lr=config["learning_rate"], gamma=config["gamma"],
                      tau=config["tau"], hidden=config["hidden_dim"], seed=config["seed"], device=device)
    elif config["algorithm"] == "qmix":
        learner = QMIX(**common, state_dim=224, learning_rate=config["learning_rate"],
                       gamma=config["gamma"], tau=config["tau"], hidden_dim=config["hidden_dim"],
                       mixing_dim=config["mixing_dim"], hypernet_dim=config["hypernet_dim"],
                       seed=config["seed"], device=device)
    else:
        learner = MAPPO(**common, state_dim=224, learning_rate=config["learning_rate"],
                        gamma=config["gamma"], gae_lambda=config["gae_lambda"],
                        clip_ratio=config["clip_ratio"], entropy_coef=config["entropy_coef"],
                        value_coef=config["value_coef"], hidden_dim=config["hidden_dim"],
                        ppo_epochs=config["ppo_epochs"], minibatch_size=config["minibatch_size"],
                        seed=config["seed"], device=device)
    return learner


def _load_learner_checkpoint(algorithm, path, device="cpu"):
    if algorithm == "vdn":
        from marl.vdn import VDN
        return VDN.from_checkpoint(path, device=device)
    if algorithm == "qmix":
        from marl.qmix import QMIX
        return QMIX.from_checkpoint(path, device=device)
    if algorithm == "mappo":
        from marl.mappo import MAPPO
        return MAPPO.from_checkpoint(path, device=device)
    raise ValueError(f"unsupported algorithm {algorithm!r}")


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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
    source_paths = [
        "scripts/train_carla_marl.py", "marl/carla_adapter.py",
        "marl/vdn.py", "marl/qmix.py", "marl/mappo.py",
        "envs/carla_env.py", "envs/reward.py", "envs/termination.py",
        "envs/obs_builder.py", "envs/v2x_channel.py", "envs/v2x_adapter.py",
        "grouping/base.py", "grouping/radius.py", "grouping/random_sel.py",
        "grouping/learned_sel.py", "scripts/milestone9/config.py",
    ]
    return {
        "git_revision": revision,
        "working_tree_dirty": dirty,
        "source_sha256": {
            rel: _hash(repo_root / rel) for rel in source_paths
            if (repo_root / rel).is_file()
        },
    }


def _run(config, *, device="cpu"):
    import torch
    from envs.carla_env import CarlaMultiAgentEnv
    from marl.buffers import ReplayBuffer
    from marl.qmix import QMIXReplayBuffer
    from marl.mappo import RolloutBuffer
    from scripts.milestone9.run_paired import build_v2x_config
    from scripts.milestone9.config import Milestone9Config

    repo_root = Path(__file__).resolve().parents[1]
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    record = {
        "experiment_id": config.get("experiment_id", output.name),
        "config": config,
        "config_path": str(config_path),
        "config_sha256": _hash(config_path),
        "algorithm": config["algorithm"], "status": "running",
        "episodes": [], "validation": [], "town03_evaluation": [],
        "checkpoints": [], "carla_reproduced": False,
        "provenance": _code_provenance(repo_root),
    }
    training_path = output / "training_metrics.csv"
    validation_path = output / "validation_metrics.csv"
    evaluation_path = output / "town03_evaluation.csv"
    heldout_evaluation_path = output / "heldout_evaluation.csv"
    all_evaluation_path = output / "evaluation_metrics.csv"
    training_fields = [
        "algorithm", "training_seed", "episode", "scenario_seed", "total_steps",
        "steps", "status", "team_reward_total", "team_success", "route_completion_fraction",
        "collision", "timeout", "outcome", "retries", "updates", "exclusion_reason",
    ]
    episode_eval_fields = [
        "algorithm", "checkpoint_training_seed", "selected_checkpoint", "seed", "town",
        "status", "reason", "retries", "steps", "team_reward_total", "team_success",
        "route_completion_fraction", "collision", "collision_severity",
        "collision_severity_recorded", "off_road", "stuck", "timeout", "outcome",
        "scenario_signature", "scenario_signature_sha256",
        "candidate_decisions", "candidate_pool_available_steps",
        "candidate_pool_size_0", "candidate_pool_size_1", "candidate_pool_size_2",
        "candidate_pool_size_3_plus",
        "group_size_0", "group_size_1", "group_size_2",
    ]
    validation_rows = []
    evaluation_rows = []
    cfg_m9 = Milestone9Config()
    v2x_cfg = build_v2x_config(cfg_m9)
    env = None
    try:
        env = CarlaMultiAgentEnv(**_environment_kwargs(config, v2x_cfg))
        agents = list(env.agents)
        adapter = CarlaMARLAdapter(agents)
        for train_seed in config["training_seeds"]:
            torch.manual_seed(int(train_seed))
            np.random.seed(int(train_seed))
            learner_config = dict(config, seed=int(train_seed))
            learner = _make_learner(learner_config, device)
            if config["algorithm"] == "vdn":
                replay = ReplayBuffer(config["replay_capacity"], 4, 56, 6)
            elif config["algorithm"] == "qmix":
                replay = QMIXReplayBuffer(config["replay_capacity"], 4, 56, 224, 6)
            else:
                replay = RolloutBuffer(config["rollout_steps"] * 4, 4, 56, 224, 6)
            total_steps = 0
            episode = 0
            excluded_episodes = 0
            seed_updates = 0
            while total_steps < int(config["total_steps"]):
                episode_seed = int(train_seed) * 100000 + episode
                retry = 0
                reset_error = None
                while True:
                    try:
                        obs_dict, reset_info = env.reset(seed=episode_seed, town="Town03")
                        if reset_info.get("route_applied") is not True:
                            raise RuntimeError("route_applied was false during training reset")
                        break
                    except Exception as exc:
                        if retry >= int(config["max_episode_retries"]):
                            reset_error = f"{type(exc).__name__}: {exc}"
                            row = {"algorithm": config["algorithm"], "training_seed": int(train_seed),
                                "episode": episode, "scenario_seed": episode_seed,
                                "total_steps": total_steps, "steps": 0, "status": "excluded",
                                "team_reward_total": None, "retries": retry,
                                "updates": 0, "exclusion_reason": reset_error}
                            record["episodes"].append(row)
                            _write_csv(training_path, record["episodes"], training_fields)
                            excluded_episodes += 1
                            episode += 1
                            obs_dict = None
                            break
                        retry += 1
                if obs_dict is None:
                    if excluded_episodes > int(config.get("max_excluded_episodes_per_seed", 3)):
                        record["status"] = "training_failed_exclusion_limit"
                        break
                    continue
                current = adapter.pack(obs_dict, env.action_masks())
                ep_return = 0.0
                ep_steps = 0
                episode_updates = 0
                final_info = {}
                terminated = truncated = False
                episode_error = None
                while total_steps < int(config["total_steps"]):
                    try:
                        if config["algorithm"] == "mappo":
                            acts, log_probs, value = learner.act_with_info(
                                current.observations, current.action_masks, current.state)
                        else:
                            fraction = min(1.0, total_steps / max(1, int(config["epsilon_fraction"] * config["total_steps"])))
                            epsilon = max(float(config["epsilon_end"]), 1.0 - fraction)
                            acts = learner.act(current.observations, current.action_masks, epsilon=epsilon)
                        next_dict, _, term, trunc, info = env.step(adapter.action_dict(acts))
                        final_info = info or {}
                        nxt = adapter.pack(next_dict, env.action_masks())
                        reward = adapter.team_reward(info)
                        terminated, truncated = adapter.episode_flags(term, trunc)
                        if config["algorithm"] == "vdn":
                            replay.add(current.observations, acts, reward, nxt.observations,
                                       terminated, nxt.action_masks, current.action_masks)
                            if len(replay) >= config["warmup"]:
                                learner.update(replay.sample(config["batch_size"], device))
                                episode_updates += 1
                                seed_updates += 1
                        elif config["algorithm"] == "qmix":
                            replay.add(current.observations, current.state, acts, reward,
                                       nxt.observations, nxt.state, terminated, nxt.action_masks,
                                       current.action_masks)
                            if len(replay) >= config["warmup"]:
                                learner.update(replay.sample(config["batch_size"], device))
                                episode_updates += 1
                                seed_updates += 1
                        else:
                            replay.add(current.observations, current.state, acts,
                                log_probs, value, reward, current.action_masks, terminated,
                                truncated, nxt.state)
                            if len(replay) >= config["rollout_steps"]:
                                learner.update(replay)
                                replay.reset()
                                episode_updates += 1
                                seed_updates += 1
                        current = nxt
                        total_steps += 1
                        ep_steps += 1
                        ep_return += reward
                        if terminated or truncated:
                            break
                    except Exception as exc:
                        episode_error = f"{type(exc).__name__}: {exc}"
                        break
                per_agent = final_info.get("per_agent", {}) or {}
                route_fraction = (
                    sum(bool((per_agent.get(agent) or {}).get("goal_reached")) for agent in agents) / len(agents)
                    if per_agent else None
                )
                collision = bool(final_info.get("collision", False)) or any(
                    bool((per_agent.get(agent) or {}).get("collision")) for agent in agents
                )
                timeout = bool(truncated) or final_info.get("ending_reason") == "timeout"
                status = "failed" if episode_error else "complete" if terminated or truncated else "incomplete_budget_end"
                outcome = "success" if final_info.get("success") else "collision" if collision else "timeout" if timeout else "other"
                row = {"algorithm": config["algorithm"], "training_seed": int(train_seed),
                    "episode": episode, "scenario_seed": episode_seed, "total_steps": total_steps,
                    "steps": ep_steps, "status": status, "team_reward_total": ep_return,
                    "team_success": bool(final_info.get("success", False)) if final_info else None,
                    "route_completion_fraction": route_fraction, "collision": collision,
                    "timeout": timeout, "outcome": outcome, "retries": retry,
                    "updates": episode_updates, "exclusion_reason": episode_error}
                record["episodes"].append(row)
                _write_csv(training_path, record["episodes"], training_fields)
                excluded_episodes += int(status == "failed")
                episode += 1
                if episode_error and excluded_episodes > int(config.get("max_excluded_episodes_per_seed", 3)):
                    record["status"] = "training_failed_exclusion_limit"
                    break
            if record.get("status") == "training_failed_exclusion_limit":
                break
            if config["algorithm"] == "mappo" and len(replay):
                learner.update(replay)
                replay.reset()
                seed_updates += 1
            checkpoint = output / f"{config['algorithm']}_seed{train_seed}.pt"
            learner.save(checkpoint)
            loaded = _load_learner_checkpoint(config["algorithm"], checkpoint, device=device)
            loaded_ok = loaded is not None
            validation_rows = _validate_checkpoint(learner, env, adapter,
                config["validation_seeds"], config["algorithm"],
                max_retries=config["max_episode_retries"])
            valid_returns = [row["team_reward_total"] for row in validation_rows if row["status"] == "complete"]
            validation_mean = float(np.mean(valid_returns)) if valid_returns else None
            record["validation"].append({"training_seed": train_seed, "episodes": validation_rows,
                "mean_complete_team_reward_total": validation_mean,
                "complete_count": len(valid_returns),
                "excluded_count": sum(row["status"] != "complete" for row in validation_rows)})
            checkpoint_info = {"path": str(checkpoint), "sha256": _hash(checkpoint),
                "training_seed": int(train_seed), "validation_mean": validation_mean,
                "validation_complete_count": len(valid_returns), "load_test_passed": loaded_ok}
            record["checkpoints"].append(checkpoint_info)
            for row in validation_rows:
                validation_rows_flat = record.setdefault("validation_rows", [])
                validation_rows_flat.append({**row, "algorithm": config["algorithm"],
                    "checkpoint_training_seed": int(train_seed), "selected_checkpoint": False})
            _write_csv(validation_path, record.get("validation_rows", []), episode_eval_fields)
            record["training_updates"] = record.get("training_updates", 0) + seed_updates
        eligible = [item for item in record["checkpoints"] if item["validation_mean"] is not None]
        if record.get("status") == "training_failed_exclusion_limit":
            eligible = []
        if eligible:
            selected = max(eligible, key=lambda item: (item["validation_mean"], -item["training_seed"]))
            selected_path = Path(selected["path"])
            frozen_path = output / f"selected_{config['algorithm']}.pt"
            shutil.copy2(selected_path, frozen_path)
            _load_learner_checkpoint(config["algorithm"], frozen_path, device=device)
            record["selected_checkpoint"] = str(frozen_path)
            record["selected_checkpoint_sha256"] = _hash(frozen_path)
            record["selected_training_seed"] = selected["training_seed"]
            record["checkpoint_selection_rule"] = config["checkpoint_selection_rule"]
            record["checkpoint_selection_candidates"] = [
                {"training_seed": item["training_seed"],
                 "validation_mean": item["validation_mean"],
                 "validation_complete_count": item["validation_complete_count"],
                 "selected": item is selected}
                for item in record["checkpoints"]
            ]
            for row in record.get("validation_rows", []):
                row["selected_checkpoint"] = row["checkpoint_training_seed"] == selected["training_seed"]
            _write_csv(validation_path, record.get("validation_rows", []), episode_eval_fields)
            selected_learner = _load_learner_checkpoint(config["algorithm"], frozen_path, device=device)
            eval_seeds = config.get("town03_evaluation_seeds", [])
            town03_evaluation = _validate_checkpoint(selected_learner, env, adapter, eval_seeds,
                config["algorithm"], town="Town03",
                max_retries=config["max_episode_retries"])
            heldout_evaluation = []
            for eval_town in config.get("evaluation_towns", []):
                heldout_evaluation.extend(_validate_checkpoint(
                    selected_learner, env, adapter, config.get("evaluation_seeds", []),
                    config["algorithm"], town=eval_town,
                    max_retries=config["max_episode_retries"]))
            record["town03_evaluation"] = town03_evaluation
            record["heldout_evaluation"] = heldout_evaluation
            town03_rows = [{**row, "algorithm": config["algorithm"],
                "checkpoint_training_seed": selected["training_seed"],
                "selected_checkpoint": True} for row in town03_evaluation]
            heldout_rows = [{**row, "algorithm": config["algorithm"],
                "checkpoint_training_seed": selected["training_seed"],
                "selected_checkpoint": True} for row in heldout_evaluation]
            evaluation_rows = town03_rows + heldout_rows
            _write_csv(evaluation_path, town03_rows, episode_eval_fields)
            _write_csv(heldout_evaluation_path, heldout_rows, episode_eval_fields)
            _write_csv(all_evaluation_path, evaluation_rows, episode_eval_fields)
            expected_evaluations = len(eval_seeds) + len(config.get("evaluation_towns", [])) * len(config.get("evaluation_seeds", []))
            complete_evaluations = sum(row["status"] == "complete" for row in evaluation_rows)
            record["town03_evaluation_complete_count"] = sum(
                row["status"] == "complete" for row in town03_evaluation)
            record["town03_evaluation_excluded_count"] = len(town03_evaluation) - record["town03_evaluation_complete_count"]
            record["all_town_evaluation_complete_count"] = complete_evaluations
            record["all_town_evaluation_excluded_count"] = expected_evaluations - complete_evaluations
            record["status"] = (
                "training_validation_evaluation_complete"
                if expected_evaluations > 0 and complete_evaluations == expected_evaluations
                else "town03_evaluation_incomplete"
            )
        else:
            record["selected_checkpoint"] = None
            record["status"] = "validation_failed"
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
            and record.get("cleanup_diagnostics", {}).get("isolation_verified") is True
            and record.get("training_updates", 0) > 0
            and any(item.get("load_test_passed") for item in record.get("checkpoints", []))
        )
        if not record.get("carla_reproduced") and record.get("status") == "running":
            record["status"] = "failed"
        (output / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            from scripts.carla_marl_results import generate_experiment_report
            generate_experiment_report(output)
            record["results_summary_path"] = str(output / "results_summary.json")
            (output / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        except Exception as exc:
            record["visualization_error"] = f"{type(exc).__name__}: {exc}"
            (output / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    resolved = validate_training_config(config)
    if args.dry_run:
        print(json.dumps({"validation": resolved, "note": "dry-run only; no CARLA or learner instantiated"}, indent=2))
        return 0
    result = _run(config, device=args.device)
    print(json.dumps({"status": result["status"],
                      "carla_reproduced": result.get("carla_reproduced", False),
                      "experiment_id": result.get("experiment_id"),
                      "selected_checkpoint": result.get("selected_checkpoint")}, indent=2))
    return 0 if result.get("carla_reproduced") else 1


if __name__ == "__main__":
    raise SystemExit(main())
