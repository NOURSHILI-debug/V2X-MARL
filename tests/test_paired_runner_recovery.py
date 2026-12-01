"""Paired runner: recovery, ordering and the decision log."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.milestone9.run_paired as runner
from fake_study_env import FakeStudyEnv
from scripts.milestone9.config import default_config
from scripts.milestone9.logging import ExperimentLayout, sha256_file
from scripts.milestone9.validate_pair import validate_pair

PAIRS = [(1, 0), (2, 0), (3, 0), (4, 0)]


class Simulator:
    """Install the fake environment and choose which seeds fail."""

    def __init__(self, monkeypatch):
        self.failing: set[int] = set()
        self.started: list[tuple[int, str]] = []
        outer = self

        class Env(FakeStudyEnv):
            def __init__(self, **kwargs):
                outer.started.append((kwargs["seed"], kwargs["selection_mode"]))
                super().__init__(fail_reset=lambda env: env.seed in outer.failing, **kwargs)

        monkeypatch.setitem(sys.modules, "envs.carla_env", SimpleNamespace(CarlaMultiAgentEnv=Env))


@pytest.fixture
def simulator(monkeypatch):
    return Simulator(monkeypatch)


def _run(root, *, resume=False, pairs=PAIRS, cfg=None):
    return runner.run_paired_experiment(
        cfg or default_config(), experiment_id="exp", results_root=root, pairs=pairs, resume=resume)


def _manifest(root):
    return json.loads((root / "exp" / "metadata" / "manifest.json").read_text(encoding="utf-8"))


def test_a_crashed_simulator_stops_the_run_instead_of_failing_every_pair(tmp_path, simulator):
    simulator.failing = {2, 3, 4}
    summary = _run(tmp_path)
    assert summary["interrupted"] is True
    assert "run the same command with --resume" in summary["fatal_error"]
    assert summary["pairs_processed"] == 3 and summary["pairs_failed_to_run"] == 2
    assert not any(seed == 4 for seed, _ in simulator.started)
    assert _manifest(tmp_path)["status"] == "incomplete"


def test_resume_keeps_finished_pairs_and_retries_only_failures(tmp_path, simulator):
    simulator.failing = {2, 3}
    _run(tmp_path)
    finished = tmp_path / "exp" / "summaries" / "exp__seed1__ep0.json"
    before = sha256_file(finished)
    orders = {}

    simulator.failing, simulator.started = set(), []
    summary = _run(tmp_path, resume=True)
    assert {seed for seed, _ in simulator.started} == {2, 3, 4}
    assert sha256_file(finished) == before
    assert summary["all_pairs_processed"] and summary["pairs_failed_to_run"] == 0
    assert summary["pairs_valid_for_analysis"] == 4, summary["pairs"][0]["validation"]
    assert summary["episodes_count"] == 8
    orders = [pair["strategy_order"] for pair in summary["pairs"]]
    assert [pair["attempt"] for pair in summary["pairs"]] == [1, 2, 2, 1]

    # Resuming cannot change the order in which strategies run.
    fresh = _run(tmp_path / "fresh")
    assert orders == [pair["strategy_order"] for pair in fresh["pairs"]]

    # Failed attempts are kept, and the manifest describes the current files.
    manifest = _manifest(tmp_path)
    assert manifest["status"] == "completed" and len(manifest["resumes"]) == 1
    assert [a["pair_id"] for a in manifest["interrupted_attempts"]] == [
        "exp__seed2__ep0", "exp__seed3__ep0"]
    assert list((tmp_path / "exp" / "interrupted" / "001").rglob("*.json"))
    paths = [item["path"] for item in manifest["files"]]
    assert len(paths) == len(set(paths))
    for item in manifest["files"]:
        assert sha256_file(tmp_path / "exp" / item["path"]) == item["sha256"]


def test_resume_never_repeats_a_pair_because_of_its_result(tmp_path, simulator, monkeypatch):
    monkeypatch.setattr(runner, "validate_pair", lambda *a, **k: SimpleNamespace(
        valid=False, to_dict=lambda: {"issues": [{"field": "initial_state"}]}))
    summary = _run(tmp_path, pairs=PAIRS[:2])
    assert summary["pairs_valid_for_analysis"] == 0 and summary["all_pairs_processed"]
    simulator.started = []
    again = _run(tmp_path, resume=True, pairs=PAIRS[:2])
    assert simulator.started == []
    assert again["pairs_valid_for_analysis"] == 0


def test_retries_are_limited(tmp_path, simulator):
    simulator.failing = {1}
    _run(tmp_path, pairs=PAIRS[:1])
    for expected in (2, 3, 3):
        summary = _run(tmp_path, resume=True, pairs=PAIRS[:1])
        assert summary["pairs"][0]["attempt"] == expected
    simulator.started = []
    _run(tmp_path, resume=True, pairs=PAIRS[:1])
    assert simulator.started == []


def test_resume_refuses_different_settings_and_starts_when_nothing_exists(tmp_path, simulator):
    assert _run(tmp_path, resume=True, pairs=PAIRS[:1])["all_pairs_processed"]
    data = default_config().to_dict()
    data["seeds"]["selection_seed_base"] = 1
    with pytest.raises(ValueError, match="configuration is different"):
        _run(tmp_path, resume=True, cfg=type(default_config()).from_dict(data))
    with pytest.raises(FileExistsError):
        _run(tmp_path, pairs=PAIRS[:1])


def test_setting_one_pair_aside_does_not_touch_similar_names(tmp_path):
    layout = ExperimentLayout(tmp_path, "exp")
    for name in ("exp__seed1__ep1__random_k.json", "exp__seed1__ep10__random_k.json"):
        path = layout.paths["episodes"] / name
        path.write_text("{}", encoding="utf-8")
        layout.register_file(path, "episode")
    assert layout.set_aside_pair("exp__seed1__ep1") == 1
    assert [p.name for p in layout.paths["episodes"].iterdir()] == ["exp__seed1__ep10__random_k.json"]
    assert len(layout.manifest["files"]) == 1
    assert layout.set_aside_pair("exp__seed1__ep1") == 1  # nothing left to move


def test_command_line_needs_an_explicit_mode_and_safe_resume():
    assert runner.main([]) == 2
    for arguments in (["--pilot", "--run-all"], ["--pilot", "--resume"], ["--run-all", "--resume"]):
        with pytest.raises(SystemExit):
            runner.main(arguments)


def test_every_strategy_runs_equally_often_in_every_position():
    strategies = ["learned_k", "fixed_radius_k", "random_k"]
    orders = [runner.choose_strategy_order(strategies, None, True, i) for i in range(6)]
    for position in range(3):
        counts = [sum(order[position] == s for order in orders) for s in strategies]
        assert counts == [2, 2, 2]
    # Each strategy also directly follows each other strategy equally often.
    followers = [(order[i], order[i + 1]) for order in orders for i in range(2)]
    assert {followers.count(pair) for pair in followers} == {2}


# ---- decision log ----------------------------------------------------------
def test_slot_identities_use_the_position_at_decision_time(simulator, monkeypatch):
    """Moving during the step must not reorder the logged teammates (D16)."""

    class MovingEnv(FakeStudyEnv):
        def step(self, actions):
            result = super().step(actions)
            if self.steps == 2:
                # cav_0 and cav_2 were equally far from cav_1 when it decided.
                # Now cav_2 is closer, which would swap the two slots.
                self.vehicles["cav_1"].get_transform().location.y += 5.0
            return result

    monkeypatch.setitem(
        sys.modules, "envs.carla_env", SimpleNamespace(CarlaMultiAgentEnv=MovingEnv))
    record = runner.run_episode(
        default_config(), experiment_id="slots", scenario_seed=2, episode_index=0,
        strategy="nearest_k", controller=SimpleNamespace(act=lambda obs, action_mask=None: 0))
    assert record["execution_status"] == "success", record["failure_reason"]
    row = next(r for r in record["steps"] if r["agent_id"] == "cav_1" and r["step"] == 2)
    summary = row["observation_summary"]
    assert summary["candidate_slot_actor_ids"] == [100, 102, None, None, None, None]
    # The policy's own input agrees: slot 0 is cav_0 (y=0), slot 1 is cav_2.
    positions = [slot["rel_y_m"] for slot in summary["selected_relative_positions_m"]]
    assert positions == pytest.approx([-14.0, 14.0])
    first = next(r for r in record["steps"] if r["agent_id"] == "cav_0" and r["step"] == 1)
    assert first["cold_start"] is True
    assert first["observation_summary"]["candidate_slot_actor_ids"] == [None] * 6


def test_grouping_summary_excludes_finished_agents_and_the_first_decision():
    def row(size, pool, active=True, first=False):
        return {"decision_active": active, "cold_start": first,
                "selected_count": size, "candidate_pool_size": pool}

    summary = runner.summarize_grouping([
        row(0, 0, first=True), row(2, 3), row(1, 1), row(0, 0), row(2, 2),
        row(2, 3, active=False), {"decision_active": True, "selected_count": None},
    ])
    assert summary == {
        "decisions": 4, "cold_start_decisions": 1,
        "mean_group_size": 1.25, "mean_candidate_count": 1.5,
        "candidate_availability": 0.75, "selection_frequency": 0.75,
        "group_size_counts": {"0": 1, "1": 1, "2": 2},
        "candidate_count_counts": {"0": 1, "1": 1, "2": 1, "3+": 1},
    }
    assert runner.summarize_grouping([])["mean_group_size"] is None


def test_pairs_with_unrecorded_routes_are_invalid(tmp_path, simulator):
    """Two empty routes are equal, so they must not count as a match (D20)."""
    summary = _run(tmp_path, pairs=PAIRS[:1])
    episodes = [json.loads((tmp_path / "exp" / "episodes" / f"{e['episode_id']}.json").read_text(
        encoding="utf-8")) for e in summary["pairs"][0]["episodes"].values()]
    assert validate_pair(*episodes).valid
    for episode in episodes:
        episode["initial_scenario"]["initial_state"]["cav_0"]["route"] = []
    report = validate_pair(*episodes)
    assert not report.valid
    assert any("route_recorded" in issue.field for issue in report.issues)


def test_pairs_with_different_group_size_control_are_invalid(tmp_path, simulator):
    summary = _run(tmp_path, pairs=PAIRS[:1])
    episodes = [json.loads((tmp_path / "exp" / "episodes" / f"{e['episode_id']}.json").read_text(
        encoding="utf-8")) for e in summary["pairs"][0]["episodes"].values()]
    episodes[1]["config"]["environment"]["group_size_control"] = "matched_fixed_radius"
    assert any("group_size_control" in issue.field for issue in validate_pair(*episodes).issues)


def test_untrained_selector_files_are_refused(tmp_path):
    from grouping import LearnedSelector
    from scripts.milestone9.config import LearnedSelectorConfig

    checkpoint, provenance = tmp_path / "s.npz", tmp_path / "p.json"
    LearnedSelector.from_weights(np.zeros(7)).save(checkpoint)
    provenance.write_text('{"status": "trained", "evaluation_data_used": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="every feature weight is zero"):
        runner.load_verified_selector(LearnedSelectorConfig(
            str(checkpoint), sha256_file(checkpoint), str(provenance), sha256_file(provenance)))
