"""Run the complete CARLA training script against a fake simulator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import scripts.carla_marl_results as results_module
import scripts.train_carla_marl as trainer
from fake_study_env import FakeStudyEnv

ALGORITHMS = ("vdn", "qmix", "mappo")


@pytest.fixture(autouse=True)
def _skip_figures(monkeypatch):
    monkeypatch.setattr(results_module, "generate_experiment_report", lambda _path: {})


def _config(algorithm, output, **changes):
    config = json.loads(Path(f"configs/m224b_main_{algorithm}.json").read_text(encoding="utf-8"))
    config.update({
        "training_seeds": [11, 12], "minimum_training_seeds": 2,
        "validation_seeds": [21, 22], "town03_evaluation_seeds": [31, 32, 33],
        "total_steps": 24, "checkpoint_interval_steps": 10, "hidden_dim": 8,
        "output_dir": str(output),
    })
    if algorithm == "mappo":
        config.update({"rollout_steps": 8, "ppo_epochs": 1, "minibatch_size": 4})
    else:
        config.update({"warmup": 8, "batch_size": 4, "replay_capacity": 64})
    config.update(changes)
    return config


def _run(config, *, resume=False, **env_options):
    envs = []

    def make_env(_config):
        envs.append(FakeStudyEnv(**env_options))
        return envs[-1]

    trainer.validate_training_config(config, resume=resume)
    record = trainer._run(config, resume=resume, make_env=make_env)
    return record, envs[0]


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_trains_validates_selects_and_evaluates(algorithm, tmp_path):
    output = tmp_path / "run"
    record, env = _run(_config(algorithm, output))

    assert record["status"] == "training_validation_evaluation_complete"
    assert record["carla_reproduced"] is True
    assert record["training_updates"] > 0
    assert env.closed == 1
    # Held-out towns are never used, and no partition shares an episode.
    assert {reset["town"] for reset in env.resets} == {"Town03"}
    assert record["heldout_evaluation"] == []
    training = {row["scenario_seed"] for row in record["episodes"]}
    assert not training & {21, 22, 31, 32, 33}

    # Every training seed keeps its own validated checkpoint and evaluation.
    selected = record["selected_checkpoints_by_training_seed"]
    assert set(selected) == {"11", "12"}
    for seed, item in selected.items():
        assert item["sha256"] == trainer._hash(output / f"selected_{algorithm}_seed{seed}.pt")
        assert item["validation_complete_count"] == 2
    assert len(record["checkpoints"]) >= 4  # interval and final checkpoints per seed
    evaluation = _rows(output / "town03_evaluation.csv")
    assert sorted((r["checkpoint_training_seed"], r["seed"]) for r in evaluation) == sorted(
        (seed, scenario) for seed in ("11", "12") for scenario in ("31", "32", "33"))

    # Metrics mean what they say.
    timeout = next(row for row in evaluation if row["seed"] == "32")
    assert timeout["timeout"] == "True" and timeout["outcome"] == "timeout"
    assert float(timeout["agent_goal_fraction"]) == 0.25  # only cav_3
    assert float(timeout["route_progress"]) == pytest.approx((0.5 * 3 + 1.0) / 4)
    assert int(timeout["group_size_2"]) > 0
    assert all(row["candidate_decisions"] for row in _rows(output / "training_metrics.csv"))


def test_validation_and_evaluation_scenarios_match_across_algorithms(tmp_path):
    episodes = {}
    for algorithm in ALGORITHMS:
        _, env = _run(_config(algorithm, tmp_path / algorithm))
        episodes[algorithm] = {
            (r["seed"], r["selection_seed"], r["v2x_seed"]) for r in env.resets if r["seed"] < 100}
        assert all(r["selection_seed"] is not None and r["v2x_seed"] is not None for r in env.resets)
    assert episodes["vdn"] == episodes["qmix"] == episodes["mappo"]
    assert {seed for seed, _, _ in episodes["vdn"]} == {21, 22, 31, 32, 33}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_training_is_reproducible_and_seeds_are_independent(algorithm, tmp_path):
    def weights(record, seed):
        from marl.checkpoints import load_learner_checkpoint

        path = record["selected_checkpoints_by_training_seed"][seed]["path"]
        learner = load_learner_checkpoint(algorithm, path)
        network = {"vdn": "q", "qmix": "agent_q", "mappo": "actor"}[algorithm]
        return np.concatenate([
            p.detach().numpy().ravel() for p in getattr(learner, network).parameters()])

    first, _ = _run(_config(algorithm, tmp_path / "a"))
    second, _ = _run(_config(algorithm, tmp_path / "b"))
    assert first["episodes"] == second["episodes"]
    np.testing.assert_array_equal(weights(first, "11"), weights(second, "11"))
    assert not np.array_equal(weights(first, "11"), weights(first, "12"))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_learners_store_the_real_last_state_on_timeouts(algorithm, tmp_path, monkeypatch):
    stored = []
    original = trainer._TrainingRun._learn

    def spy(self, learner, buffer, current, acted, reward, target, terminated, truncated):
        stored.append((target, terminated, truncated))
        return original(self, learner, buffer, current, acted, reward, target, terminated, truncated)

    monkeypatch.setattr(trainer._TrainingRun, "_learn", spy)
    _run(_config(algorithm, tmp_path / "run"))
    timeouts = [target for target, terminated, truncated in stored if truncated and not terminated]
    successes = [target for target, terminated, _ in stored if terminated]
    assert timeouts and successes
    for target in timeouts:
        assert target.state.any()
        assert target.action_masks[3].tolist() == [True] + [False] * 5  # cav_3 had finished
        assert target.action_masks[0].sum() > 1
    assert all(not target.state.any() for target in successes)


def test_step_errors_are_recorded_and_split_mappo_rollouts(tmp_path, monkeypatch):
    boundaries = []
    from marl.mappo import RolloutBuffer

    original = RolloutBuffer.mark_boundary
    monkeypatch.setattr(RolloutBuffer, "mark_boundary",
                        lambda self: (boundaries.append(len(self)), original(self)))
    failed = set()

    def fail_once(env):
        if env.seed == 1100001 and env.steps == 2 and env.seed not in failed:
            failed.add(env.seed)
            return True
        return False

    record, _ = _run(_config("mappo", tmp_path / "run"), fail_step=fail_once)
    row = next(row for row in record["episodes"] if row["scenario_seed"] == 1100001)
    assert row["status"] == "failed" and "simulated CARLA step failure" in row["exclusion_reason"]
    assert boundaries
    assert record["status"] == "training_validation_evaluation_complete"


def test_learner_errors_stop_the_run_instead_of_looking_like_simulator_failures(tmp_path, monkeypatch):
    from marl.vdn import VDN

    def broken(self, _batch):
        raise FloatingPointError("loss is not finite")

    monkeypatch.setattr(VDN, "update", broken)
    with pytest.raises(FloatingPointError):
        _run(_config("vdn", tmp_path / "run"))
    saved = json.loads((tmp_path / "run" / "provenance.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed" and saved["carla_reproduced"] is False


# ---- resume ----------------------------------------------------------------
def test_interrupted_training_resumes_with_the_same_result(tmp_path, monkeypatch):
    reference, _ = _run(_config("vdn", tmp_path / "reference"))
    output = tmp_path / "run"
    config = _config("vdn", output)
    stopped, env = _run(config, fail_reset=lambda env: env.seed // 100000 == 12 and env.seed % 100 >= 1)
    assert stopped["status"] == "training_failed_exclusion_limit"  # not overwritten (D15)
    assert stopped["carla_reproduced"] is False and env.closed == 1
    state = json.loads((output / "run_state.json").read_text(encoding="utf-8"))
    assert state["completed_training_seeds"] == [11]
    first_seed_file = output / "vdn_seed11.pt"
    before = first_seed_file.read_bytes()

    resumed, env = _run(config, resume=True)
    assert resumed["status"] == "training_validation_evaluation_complete"
    assert resumed["carla_reproduced"] is True
    assert first_seed_file.read_bytes() == before
    # The finished seed is not trained again.
    assert not any(reset["seed"] // 100000 == 11 for reset in env.resets)
    assert resumed["episodes"] == reference["episodes"]
    assert resumed["training_updates"] == reference["training_updates"]
    means = lambda record: [(c["training_seed"], c["total_steps"], c["validation_mean"])
                            for c in record["checkpoints"]]
    assert means(resumed) == means(reference)
    # Evidence of the interrupted attempt is kept, not deleted.
    assert (output / "interrupted" / "001" / "provenance.json").is_file()
    assert resumed["resumes"][0]["previous_status"] == "training_failed_exclusion_limit"


def test_a_crash_during_validation_does_not_repeat_training(tmp_path):
    config = _config("vdn", tmp_path / "run", validation_seeds=[21, 22, 23])
    stopped, _ = _run(config, fail_reset=lambda env: env.seed in (21, 22, 23))
    assert stopped["status"] == "interrupted"
    assert "CARLA may have stopped" in stopped["failure_reason"]
    assert stopped["completed_training_seeds"] == [11]
    resumed, env = _run(config, resume=True)
    assert resumed["status"] == "training_validation_evaluation_complete"
    assert not any(reset["seed"] // 100000 == 11 for reset in env.resets)


def test_only_episodes_that_failed_to_run_are_repeated(tmp_path):
    config = _config("vdn", tmp_path / "run")
    stopped, _ = _run(config, fail_reset=lambda env: env.seed == 32)
    assert stopped["status"] == "town03_evaluation_incomplete"
    assert stopped["town03_evaluation_excluded_count"] == 2
    resumed, env = _run(config, resume=True)
    assert resumed["status"] == "training_validation_evaluation_complete"
    assert [reset["seed"] for reset in env.resets] == [32, 32]  # once per training seed


def test_resume_refuses_changed_settings_code_or_checkpoints(tmp_path, monkeypatch):
    output = tmp_path / "run"
    config = _config("vdn", output)
    with pytest.raises(ValueError, match="nothing to resume"):
        trainer.validate_training_config(config, resume=True)
    _run(config)
    with pytest.raises(ValueError, match="Use --resume"):
        trainer.validate_training_config(config)
    with pytest.raises(ValueError, match="configuration is different"):
        _run({**config, "learning_rate": 0.5}, resume=True)

    real = trainer._code_provenance
    changed = real(Path("."))
    changed["source_sha256"]["marl/vdn.py"] = "0" * 64
    monkeypatch.setattr(trainer, "_code_provenance", lambda _root: changed)
    with pytest.raises(ValueError, match="marl/vdn.py"):
        _run(config, resume=True)
    monkeypatch.setattr(trainer, "_code_provenance", real)

    (output / "vdn_seed11.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or was modified"):
        _run(config, resume=True)


# ---- checkpoint selection and validation -----------------------------------
def _checkpoint(seed, steps, mean, complete):
    return {"training_seed": seed, "total_steps": steps, "validation_mean": mean,
            "validation_complete_count": complete}


def test_one_lucky_validation_episode_cannot_win_and_ties_go_to_the_earlier_checkpoint():
    lucky = _checkpoint(1, 10, 99.0, 1)
    early, late = _checkpoint(1, 20, 5.0, 3), _checkpoint(1, 30, 5.0, 3)
    other = _checkpoint(2, 30, -1.0, 3)
    failed = _checkpoint(3, 30, None, 0)
    selected = trainer.select_checkpoints([lucky, late, early, other, failed], required_complete=3)
    assert selected == {1: early, 2: other}


def test_route_progress_rule_prefers_progress_over_high_reward_and_uses_secondary_metrics():
    def checkpoint(steps, reward, progress, success, collision=0.0, timeout=0.0):
        return {**_checkpoint(1, steps, reward, 3),
                "validation_route_progress": progress,
                "validation_team_success": success,
                "validation_collision_rate": collision,
                "validation_timeout_rate": timeout}

    stalled = checkpoint(10, -5.0, 0.02, 0.0)
    driving = checkpoint(20, -120.0, 0.85, 0.0, collision=1.0)
    safer = checkpoint(30, -130.0, 0.85, 1.0)
    selected = trainer.select_checkpoints(
        [stalled, driving, safer], required_complete=3,
        rule=trainer.ROUTE_PROGRESS_CHECKPOINT_RULE)
    assert selected == {1: safer}


def test_training_refuses_heldout_evaluation_and_undeclared_selector_studies(tmp_path):
    def check(**changes):
        trainer.validate_training_config(_config("vdn", tmp_path / "run", **changes))

    with pytest.raises(ValueError, match="never evaluates held-out towns"):
        check(run_heldout_evaluation=True)
    with pytest.raises(ValueError, match="grouping_study"):
        check(selection_mode="random_k")
    with pytest.raises(ValueError, match="selection_radius_m"):
        check(selection_radius_m=30.0)
    with pytest.raises(ValueError, match="checkpoint_interval_steps"):
        check(checkpoint_interval_steps=0)
    with pytest.raises(ValueError, match="minimum_validation_complete_fraction"):
        check(minimum_validation_complete_fraction=0.0)
    for mode in ("random_k", "fixed_radius_k"):
        check(selection_mode=mode, grouping_study=True)
    with pytest.raises(ValueError, match="learned_k requires"):
        check(selection_mode="learned_k", grouping_study=True)
    digest = "a" * 64
    check(selection_mode="learned_k", grouping_study=True, learned_selector={
        "checkpoint_path": "s.npz", "checkpoint_sha256": digest,
        "provenance_path": "p.json", "provenance_sha256": digest})


def test_reward_diagnostics_are_logged_per_step_and_summed_per_episode(tmp_path):
    output = tmp_path / "run"
    _run(_config("vdn", output))

    cases = [
        ("training", "training_metrics.csv", "training_steps.csv",
         ("training_seed", "scenario_seed"), ("training_seed", "scenario_seed")),
        ("validation", "validation_metrics.csv", "validation_steps.csv",
         ("checkpoint_training_seed", "checkpoint_total_steps", "seed"),
         ("checkpoint_training_seed", "checkpoint_total_steps", "seed", "town")),
        ("evaluation", "town03_evaluation.csv", "town03_evaluation_steps.csv",
         ("checkpoint_training_seed", "seed"),
         ("checkpoint_training_seed", "checkpoint_total_steps", "seed", "town")),
    ]
    for phase, episode_file, step_file, episode_keys, step_keys in cases:
        steps = _rows(output / step_file)
        assert steps and all(row["phase"] == phase for row in steps)
        for row in steps:
            assert row["agent_id"] in ("cav_0", "cav_1", "cav_2", "cav_3")
            assert float(row["team_reward"]) == pytest.approx(float(row["team_reward"]))
            assert set(json.loads(row["reward_terms"])) >= {"progress", "comfort"}
            assert float(row["a_long"]) == pytest.approx(float(row["a_long"]))
            assert float(row["jerk"]) == pytest.approx(float(row["jerk"]))
            assert float(row["speed"]) == pytest.approx(float(row["speed"]))
            assert row["stuck"] in ("True", "False")
            assert row["off_road"] in ("True", "False")

        summed = {}
        team_returns = {}
        for row in steps:
            key = tuple(row[name] for name in step_keys)
            terms = summed.setdefault(key, {})
            for name, value in json.loads(row["reward_terms"]).items():
                terms[name] = terms.get(name, 0.0) + float(value)
            team = team_returns.setdefault(key, {"steps": set(), "total": 0.0})
            team["steps"].add(row["step"])
            if row["agent_id"] == "cav_0":
                team["total"] += float(row["team_reward"])

        for row in _rows(output / episode_file):
            key = tuple(row[name] for name in episode_keys)
            candidates = [(k, v) for k, v in summed.items()
                          if tuple(k[step_keys.index(name)] for name in episode_keys) == key]
            assert len(candidates) == 1
            terms = candidates[0][1]
            for name, value in terms.items():
                assert float(row[f"reward_term_{name}"]) == pytest.approx(value)
            assert json.loads(row["reward_terms_sum"]) == pytest.approx(
                {name: value for name, value in terms.items() if value})
            team = team_returns[candidates[0][0]]
            assert len(team["steps"]) == int(row["steps"])
            assert team["total"] == pytest.approx(float(row["team_reward_total"]))


def test_resume_preserves_reward_diagnostics(tmp_path):
    reference, _ = _run(_config("vdn", tmp_path / "reference"))
    output = tmp_path / "run"
    config = _config("vdn", output)
    stopped, _ = _run(config, fail_reset=lambda env: env.seed // 100000 == 12 and env.seed % 100 >= 1)
    assert stopped["status"] == "training_failed_exclusion_limit"
    resumed, _ = _run(config, resume=True)
    assert resumed["status"] == "training_validation_evaluation_complete"
    for name in ("training_step_rows", "validation_step_rows", "town03_evaluation_step_rows"):
        assert resumed[name] == reference[name]
