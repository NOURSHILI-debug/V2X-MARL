"""Train one existing VDN/QMIX/MAPPO learner in CARLA; dry-run is CARLA-free."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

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
    if len(train) != 2 or len(set(train)) != 2:
        raise ValueError("exactly two distinct training seeds are required")
    if set(train) & set(validation) or set(train) & set(evaluation) or set(validation) & set(evaluation):
        raise ValueError("training, validation, and evaluation seeds must be disjoint")
    if set(config.get("evaluation_towns", [])) != {"Town04", "Town05"}:
        raise ValueError("evaluation towns must be held-out Town04 and Town05")
    if config.get("selection_mode") != "nearest_k" or config.get("selection_k") != 2:
        raise ValueError("MARL reproduction protocol fixes the existing nearest_k, k=2 observation treatment")
    if config.get("checkpoint_selection_rule") != "highest_mean_team_reward_on_complete_validation_episodes":
        raise ValueError("checkpoint selection rule is not the declared complete-episode validation rule")
    output = Path(repo_root) / config.get("output_dir", "")
    if not config.get("output_dir") or output.exists():
        raise ValueError(f"output_dir must be explicit and not already exist: {output}")
    return {"algorithm": algorithm, "town": config["town"], "training_seeds": train,
            "validation_seeds": validation, "evaluation_towns": config["evaluation_towns"],
            "observation_dim": 56, "action_count": 6,
            "central_state_dim": 224 if algorithm in {"qmix", "mappo"} else None,
            "output_dir": str(output), "carla_launched": False}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_checkpoint(learner, env, adapter, seeds, algorithm):
    results = []
    for seed in seeds:
        try:
            observations, _ = env.reset(seed=int(seed), town="Town03")
        except Exception as exc:
            results.append({"seed": int(seed), "status": "excluded", "reason": repr(exc),
                            "team_reward_total": None, "steps": 0})
            continue
        current = adapter.pack(observations, env.action_masks())
        total = 0.0
        steps = 0
        ended = False
        while steps < env.max_steps:
            if algorithm == "mappo":
                actions = learner.act(current.observations, current.action_masks, deterministic=True)
            else:
                actions = learner.act(current.observations, current.action_masks, epsilon=0.0)
            next_dict, _, terminated, truncated, info = env.step(adapter.action_dict(actions))
            current = adapter.pack(next_dict, env.action_masks())
            total += adapter.team_reward(info)
            term, trunc = adapter.episode_flags(terminated, truncated)
            steps += 1
            if term or trunc:
                ended = True
                break
        results.append({"seed": int(seed), "status": "complete" if ended else "incomplete",
                        "team_reward_total": float(total), "steps": steps})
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


def _run(config, *, device="cpu"):
    import torch
    from envs.carla_env import CarlaMultiAgentEnv
    from envs.v2x_channel import V2XConfig
    from marl.buffers import ReplayBuffer
    from marl.qmix import QMIXReplayBuffer
    from marl.mappo import RolloutBuffer
    from scripts.milestone9.run_paired import build_v2x_config
    from scripts.milestone9.config import Milestone9Config

    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    record = {"config": config, "algorithm": config["algorithm"], "status": "running",
              "episodes": [], "validation": [], "carla_reproduced": False}
    cfg_m9 = Milestone9Config()
    v2x_cfg = build_v2x_config(cfg_m9)
    env = CarlaMultiAgentEnv(town="Town03", n_agents=4, seed=config["seed"],
        selection_mode="nearest_k", selection_k=2, candidate_source="v2x", v2x_config=v2x_cfg,
        v2x_seed=config["seed"], max_steps=config["max_steps"])
    agents = list(env.agents)
    adapter = CarlaMARLAdapter(agents)
    try:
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
            while total_steps < int(config["total_steps"]):
                episode_seed = int(train_seed) * 100000 + episode
                retry = 0
                while True:
                    try:
                        obs_dict, _ = env.reset(seed=episode_seed, town="Town03")
                        break
                    except Exception as exc:
                        if retry >= int(config["max_episode_retries"]):
                            record["episodes"].append({"seed": train_seed, "episode": episode,
                                "status": "excluded", "reason": repr(exc), "retries": retry})
                            episode += 1
                            obs_dict = None
                            break
                        retry += 1
                if obs_dict is None:
                    continue
                current = adapter.pack(obs_dict, env.action_masks())
                ep_return = 0.0
                ep_steps = 0
                while total_steps < int(config["total_steps"]):
                    if config["algorithm"] == "mappo":
                        acts, log_probs, value = learner.act_with_info(current.observations,
                            current.action_masks, current.state)
                    else:
                        fraction = min(1.0, total_steps / max(1, int(config["epsilon_fraction"] * config["total_steps"])))
                        epsilon = max(float(config["epsilon_end"]), 1.0 - fraction)
                        acts = learner.act(current.observations, current.action_masks, epsilon=epsilon)
                    next_dict, _, term, trunc, info = env.step(adapter.action_dict(acts))
                    nxt = adapter.pack(next_dict, env.action_masks())
                    reward = adapter.team_reward(info)
                    terminated, truncated = adapter.episode_flags(term, trunc)
                    if config["algorithm"] == "vdn":
                        replay.add(current.observations, acts, reward, nxt.observations,
                                   terminated, nxt.action_masks, current.action_masks)
                        if len(replay) >= config["warmup"]:
                            learner.update(replay.sample(config["batch_size"], device))
                    elif config["algorithm"] == "qmix":
                        replay.add(current.observations, current.state, acts, reward,
                                   nxt.observations, nxt.state, terminated, nxt.action_masks,
                                   current.action_masks)
                        if len(replay) >= config["warmup"]:
                            learner.update(replay.sample(config["batch_size"], device))
                    else:
                        replay.add(current.observations, current.state, acts,
                            log_probs, value, reward, current.action_masks, terminated,
                            truncated, nxt.state)
                        if len(replay) >= config["rollout_steps"]:
                            learner.update(replay)
                            replay.reset()
                    current = nxt
                    total_steps += 1
                    ep_steps += 1
                    ep_return += reward
                    if terminated or truncated:
                        break
                record["episodes"].append({"seed": train_seed, "episode": episode,
                    "status": "complete" if terminated or truncated else "incomplete",
                    "steps": ep_steps, "team_reward_total": ep_return, "retries": retry})
                episode += 1
            if config["algorithm"] == "mappo" and len(replay):
                learner.update(replay)
                replay.reset()
            checkpoint = output / f"{config['algorithm']}_seed{train_seed}.pt"
            learner.save(checkpoint)
            validation_rows = _validate_checkpoint(learner, env, adapter,
                config["validation_seeds"], config["algorithm"])
            valid_returns = [row["team_reward_total"] for row in validation_rows if row["status"] == "complete"]
            validation_mean = float(np.mean(valid_returns)) if valid_returns else None
            record["validation"].append({"training_seed": train_seed, "episodes": validation_rows,
                "mean_complete_team_reward_total": validation_mean})
            record.setdefault("checkpoints", []).append({"path": str(checkpoint), "sha256": _hash(checkpoint),
                "training_seed": train_seed, "validation_mean": validation_mean})
        eligible = [item for item in record["checkpoints"] if item["validation_mean"] is not None]
        if eligible:
            selected = max(eligible, key=lambda item: (item["validation_mean"], -item["training_seed"]))
            record["selected_checkpoint"] = selected["path"]
            record["checkpoint_selection_rule"] = config["checkpoint_selection_rule"]
        else:
            record["selected_checkpoint"] = None
            record["status"] = "validation_failed"
        if record["status"] != "validation_failed":
            record["status"] = "training_and_validation_complete_evaluation_pending"
        record["carla_reproduced"] = False
        (output / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    finally:
        env.close()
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
    print(json.dumps({"status": result["status"], "carla_reproduced": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
