"""Selector training safety, preflight, M2.24 integrity and the readiness check."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from grouping import LearnedSelector
from scripts.milestone9 import preflight, reproducibility
from scripts.milestone9 import train_learned_selector as training
from scripts.milestone9.project_readiness import check_readiness
from test_project_readiness import _protocol as readiness_protocol


# ---- selector training -----------------------------------------------------
def _config(root, **changes):
    values = dict(
        training_seeds=(11, 12), validation_seeds=(21,), evaluation_seeds=(31,),
        generations=3, population_size=4, sigma=0.2, learning_rate=0.1, optimizer_seed=8,
        max_retries=0, min_valid_fraction=0.5,
        checkpoint_path=str(root / "selector.npz"), trace_path=str(root / "trace.jsonl"),
        provenance_path=str(root / "provenance.json"))
    values.update(changes)
    return training.SelectorTrainingConfig(**values)


def _score(weights, target):
    return {"status": "success", "complete": True,
            "team_reward_total": -float(np.sum((np.asarray(weights) - target) ** 2))}


def test_the_untrained_starting_point_is_never_saved_as_learned(tmp_path):
    # Zero weights are the best possible answer here, so training cannot help.
    result = training.train(_config(tmp_path), lambda **k: _score(k["weights"], 0.0))
    provenance = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert result["selected_vector_id"] != "validation-center-0000"
    assert result["beats_untrained_reference"] is False
    assert provenance["beats_untrained_reference"] is False
    assert provenance["untrained_reference_validation"]["mean"] == 0.0
    assert [v["untrained_reference"] for v in provenance["validation_candidates"]] == [
        True, False, False, False]
    assert np.any(LearnedSelector.load(tmp_path / "selector.npz").weights)


def test_useful_training_is_reported_as_better_than_the_reference(tmp_path):
    result = training.train(_config(tmp_path), lambda **k: _score(k["weights"], 1.0))
    assert result["beats_untrained_reference"] is True


def test_a_crash_discards_the_generation_and_resume_gives_the_same_selector(tmp_path):
    reference = tmp_path / "reference"
    training.train(_config(reference), lambda **k: _score(k["weights"], 0.5))

    crashed = tmp_path / "crashed"
    state = {"episodes": 0, "crash": True}

    def unreliable(**kwargs):
        state["episodes"] += 1
        if state["crash"] and state["episodes"] == 12:  # partway through generation 1
            raise training.TrainingInterrupted("CARLA stopped")
        return _score(kwargs["weights"], 0.5)

    resume = crashed / "resume_state.json"
    with pytest.raises(training.TrainingInterrupted):
        training.train(_config(crashed), unreliable, resume_path=resume)
    assert json.loads(resume.read_text(encoding="utf-8"))["next_generation"] == 1
    assert not (crashed / "selector.npz").exists()

    # The configuration hash includes the output paths, so resume in place.
    state["crash"] = False
    training.train(_config(crashed), unreliable, resume_path=resume)
    np.testing.assert_array_equal(
        LearnedSelector.load(crashed / "selector.npz").weights,
        LearnedSelector.load(reference / "selector.npz").weights)


def test_repeated_episode_failures_are_treated_as_a_stopped_simulator(monkeypatch):
    import scripts.milestone9.run_paired as runner

    monkeypatch.setattr(runner, "build_controller", lambda cfg: object())
    monkeypatch.setattr(runner, "run_episode", lambda *a, **k: {
        "execution_status": "failed", "failure_reason": "connection lost"})
    evaluate = training.make_m9_episode_evaluator()
    arguments = dict(weights=np.ones(7), seed=1, repeat=0, attempt=0, split="training",
                     step=0, vector_id="v", selection_k=2)
    for _ in range(training.MAX_CONSECUTIVE_FAILURES - 1):
        assert evaluate(**arguments)["status"] == "failed"
    with pytest.raises(training.TrainingInterrupted, match="connection lost"):
        evaluate(**arguments)
    with pytest.raises(ValueError, match="does not accept evaluation"):
        evaluate(**{**arguments, "split": "evaluation"})


def test_selector_command_line_needs_an_explicit_policy_and_mode():
    config = ["--config-json", "configs/milestone9_selector_training.json"]
    assert training.main([*config, "--dry-run"]) == 0
    for arguments in ([], ["--execute"], ["--dry-run", "--execute"], ["--dry-run", "--resume"]):
        with pytest.raises(SystemExit):
            training.main([*config, *arguments])


# ---- preflight -------------------------------------------------------------
def _fake_carla(version="0.9.16", synchronous=False, error=None):
    class ReadOnlyWorld:
        def get_settings(self):
            return SimpleNamespace(synchronous_mode=synchronous)

        def get_map(self):
            return SimpleNamespace(name="Carla/Maps/Town03")

        def __getattr__(self, name):
            raise AssertionError(f"preflight must not call world.{name}")

    class ReadOnlyClient:
        def __init__(self, host, port):
            pass

        def set_timeout(self, _seconds):
            pass

        def get_client_version(self):
            return "0.9.16"

        def get_server_version(self):
            if error is not None:
                raise RuntimeError(error)
            return version

        def get_world(self):
            return ReadOnlyWorld()

        def __getattr__(self, name):
            raise AssertionError(f"preflight must not call client.{name}")

    return SimpleNamespace(Client=ReadOnlyClient, __file__="carla.pyd")


@pytest.mark.parametrize("options, failing", [
    ({}, None),
    ({"version": "0.9.15"}, "carla_version"),
    ({"synchronous": True}, "carla_not_synchronous"),
    ({"error": "time-out"}, "carla_server"),
])
def test_preflight_only_reads_from_the_simulator(monkeypatch, options, failing):
    monkeypatch.setitem(sys.modules, "carla", _fake_carla(**options))
    results = preflight.check_carla("localhost", 2000)
    assert [name for name, item in results.items() if not item["ok"]] == ([failing] if failing else [])


def test_preflight_explains_a_missing_carla_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "carla", None)  # makes the import fail
    results = preflight.check_carla("localhost", 2000)
    assert list(results) == ["carla_package"] and not results["carla_package"]["ok"]


# ---- M2.24 -----------------------------------------------------------------
def test_committed_m224_results_are_unchanged():
    assert reproducibility.check_m224_baseline() == []


def test_changes_to_m224_results_are_detected(tmp_path):
    for name in (reproducibility.M224_BASELINE,):
        (tmp_path / name).parent.mkdir(parents=True)
        shutil.copy2(name, tmp_path / name)
    target = tmp_path / reproducibility.M224_ROOT
    shutil.copytree(reproducibility.M224_ROOT, target)
    assert reproducibility.check_m224_baseline(repo_root=tmp_path) == []

    # Checkpoints kept on the experiment computer are extra files, not changes.
    run = target / "vdn_town03_bounded_20261130_v1"
    (run / "selected_vdn.pt").write_bytes(b"weights")
    config = run / "config.json"
    config.write_bytes(config.read_bytes().replace(b"\r\n", b"\n"))
    assert reproducibility.check_m224_baseline(repo_root=tmp_path) == []

    config.write_text("{}", encoding="utf-8")
    (run / "training_metrics.csv").unlink()
    changes = reproducibility.check_m224_baseline(repo_root=tmp_path)
    assert sorted(change.rsplit(": ", 1)[1] for change in changes) == ["changed", "missing"]
    assert reproducibility.check_m224_baseline(repo_root=tmp_path / "other") != []


# ---- readiness -------------------------------------------------------------
def _with_evidence(root: Path, **overrides):
    protocol = readiness_protocol()
    protocol["group_size"]["candidate_communication_range_m"] = 50
    for name, status in protocol["algorithm_reproductions"].items():
        folder = root / "runs" / name
        folder.mkdir(parents=True, exist_ok=True)
        record = {"algorithm": name, "carla_reproduced": True, **overrides}
        (folder / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
        status.update({"carla_reproduced": True, "evidence": f"runs/{name}"})
    return protocol


def test_readiness_can_reach_go_but_only_with_verified_evidence(tmp_path):
    result = check_readiness(_with_evidence(tmp_path / "good"), repo_root=tmp_path / "good")
    assert result["status"] == "GO", result["issues"]

    # Changing the flag alone, or pointing at a failed or wrong run, is not enough.
    flag_only = readiness_protocol()
    for status in flag_only["algorithm_reproductions"].values():
        status["carla_reproduced"] = True
    issues = check_readiness(flag_only, repo_root=tmp_path)["issues"]
    assert sum("no evidence folder" in issue for issue in issues) == 3
    for index, override in enumerate(({"carla_reproduced": False}, {"algorithm": "other"})):
        root = tmp_path / f"bad{index}"
        result = check_readiness(_with_evidence(root, **override), repo_root=root)
        assert result["status"] == "NO_GO"
        assert any("not a verified CARLA run" in issue for issue in result["issues"])
    missing = _with_evidence(tmp_path / "missing")
    issues = check_readiness(missing, repo_root=tmp_path / "elsewhere")["issues"]
    assert any("evidence not found" in issue for issue in issues)
