"""Protocol rules, and the whole study (M2.25-M2.30) on a fake simulator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

import scripts.milestone9.protocol as protocol_module
from fake_study_env import FakeStudyEnv
from scripts.milestone9 import analyze_grouping, reproducibility, run_paired, study
from scripts.milestone9 import train_learned_selector as selector_training
from scripts.milestone9.config import Milestone9Config, default_config, derive_v2x_seed
from scripts.milestone9.protocol import ProtocolError
from study_helpers import freeze_small_study, load_protocol, make_policy_run, small_protocol


@pytest.fixture
def short_tmp():
    """A short folder: Windows limits full paths to 260 characters."""
    with tempfile.TemporaryDirectory(prefix="v2x") as folder:
        yield Path(folder)


@pytest.fixture
def fake_simulator(monkeypatch):
    """Replace only the CARLA environment class and record how it is created."""
    created = []

    class Env(FakeStudyEnv):
        def __init__(self, **kwargs):
            created.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setitem(sys.modules, "envs.carla_env", SimpleNamespace(CarlaMultiAgentEnv=Env))
    return created


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


# ---- the protocol itself ---------------------------------------------------
def test_checked_in_protocol_draft_is_valid():
    assert protocol_module.check_protocol(load_protocol()) == []


@pytest.mark.parametrize("change, message", [
    (lambda p: p["evaluation"].update(heldout_seeds=[2811]), "share seeds"),
    (lambda p: p["evaluation"].update(heldout_seeds=[8804, 2612]), "already used"),
    (lambda p: p["evaluation"].update(heldout_seeds=[2511]), "share seeds"),
    (lambda p: p["evaluation"].update(heldout_towns=["Town04"]), "heldout_towns"),
    (lambda p: p["evaluation"].update(development_town="Town04"), "development_town"),
    (lambda p: p["selector_training"].update(validation_seeds=[2711]), "share seeds"),
    (lambda p: p["policies"].update(training_seeds=[2311]), "at least two"),
    (lambda p: p["policies"].update(training_seeds=[2331, 2311]), "first training seeds"),
    (lambda p: p["policies"].update(selection_mode="random_k"), "selection_mode"),
    (lambda p: p["grouping"].update(strategies=["learned_k", "random_k"]), "strategies"),
    (lambda p: p["grouping"].update(selection_k=3), "selection_k"),
    (lambda p: p["grouping"].update(fixed_radius_m=30.0), "fixed_radius_m"),
    (lambda p: p["grouping"].update(group_size_controls=["natural"]), "group_size_controls"),
    (lambda p: p["grouping"].update(primary_control="natural"), "primary_control"),
    (lambda p: p["v2x"].update(packet_loss=0.1), "baseline channel"),
    (lambda p: p["analysis"].update(primary_metric="happiness"), "primary_metric"),
    (lambda p: p["analysis"].update(secondary_metric="happiness"), "secondary_metric"),
    (lambda p: p["analysis"].update(secondary_metric=p["analysis"]["primary_metric"]),
     "secondary_metric"),
    (lambda p: p["analysis"].update(minimum_replicates_confirmatory=2), "minimum_replicates"),
    (lambda p: p.pop("analysis"), "'analysis' is missing"),
])
def test_protocol_check_rejects_unsound_designs(change, message):
    protocol = load_protocol()
    change(protocol)
    issues = protocol_module.check_protocol(protocol)
    assert any(message in issue for issue in issues), issues


def test_freezing_needs_approval_committed_code_and_clean_evidence(short_tmp, monkeypatch):
    protocol = small_protocol()
    seeds = protocol["policies"]["training_seeds"]
    git_status = {"value": ""}
    monkeypatch.setattr(protocol_module, "_git",
                        lambda _r, *a: git_status["value"] if a[0] == "status" else "f" * 40)

    def freeze(name, approved_by="Someone", **run_changes):
        run = make_policy_run(short_tmp / name, "vdn", seeds, **run_changes)
        return protocol_module.freeze_protocol(
            protocol, approved_by=approved_by, policy_runs=[run], output=short_tmp / f"{name}.json")

    with pytest.raises(ProtocolError, match="name of the person"):
        freeze("a", approved_by="  ")
    with pytest.raises(ProtocolError, match="not a verified CARLA run"):
        freeze("b", carla_reproduced=False)
    with pytest.raises(ProtocolError, match="already evaluated the held-out towns"):
        freeze("c", heldout_evaluation=[{"town": "Town04"}])
    with pytest.raises(ProtocolError, match="was not trained with"):
        freeze("d", config={"algorithm": "vdn"})
    with pytest.raises(ProtocolError, match="no selected checkpoint"):
        freeze("e", selected_checkpoints_by_training_seed={})
    other_code = {"source_sha256": {**protocol_module._hash_sources(
        protocol_module.REPO_ROOT, protocol_module.RUNTIME_SOURCES), "envs/reward.py": "older"}}
    with pytest.raises(ProtocolError, match=r"different environment or learning code.*envs/reward\.py"):
        freeze("h", provenance=other_code)
    with pytest.raises(ProtocolError, match="different environment or learning code"):
        freeze("i", provenance={})
    git_status["value"] = " M envs/carla_env.py"
    with pytest.raises(ProtocolError, match="commit these files"):
        freeze("f")
    git_status["value"] = ""
    frozen = freeze("g")
    # One replicate per protocol training seed (3 seeds since decision C/D8).
    assert [r["replicate_id"] for r in frozen["payload"]["replicates"]] == [
        f"vdn_s{seed}" for seed in seeds
    ]
    with pytest.raises(ProtocolError, match="refusing to overwrite"):
        protocol_module.freeze_protocol(
            protocol, approved_by="Someone", policy_runs=[short_tmp / "g"],
            output=short_tmp / "g.json")


def test_a_modified_policy_file_cannot_be_frozen(short_tmp, monkeypatch):
    monkeypatch.setattr(protocol_module, "_git", lambda _r, *a: "")
    run = make_policy_run(short_tmp / "run", "vdn", [2311, 2321])
    (run / "selected_vdn_seed2321.pt").write_bytes(b"different")
    with pytest.raises(ProtocolError, match="does not match its provenance"):
        protocol_module.collect_replicates(small_protocol(), [run])


def test_frozen_protocol_detects_edits_and_code_changes(short_tmp, monkeypatch):
    path = freeze_small_study(short_tmp, monkeypatch)
    frozen = protocol_module.load_frozen_protocol(path)
    assert protocol_module.analysis_source_changes(frozen) == []
    with pytest.raises(ProtocolError, match="different frozen protocol"):
        protocol_module.load_frozen_protocol(path, expected_sha256="0" * 64)

    real = protocol_module._hash_sources
    monkeypatch.setattr(protocol_module, "_hash_sources",
                        lambda root, sources: {**real(root, sources), "envs/reward.py": "changed"})
    with pytest.raises(ProtocolError, match="envs/reward.py"):
        protocol_module.load_frozen_protocol(path)
    protocol_module.load_frozen_protocol(path, check_runtime=False)
    monkeypatch.setattr(protocol_module, "_hash_sources", real)

    edited = _read(path)
    edited["payload"]["protocol"]["analysis"]["primary_metric"] = "team_success"
    path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ProtocolError, match="modified after it was frozen"):
        protocol_module.load_frozen_protocol(path)


def test_text_hashes_ignore_windows_line_endings(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "b.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (tmp_path / "a.pt").write_bytes(b"1\n")
    (tmp_path / "b.pt").write_bytes(b"1\r\n")
    digest = protocol_module.content_sha256
    assert digest(tmp_path / "a.py") == digest(tmp_path / "b.py")
    assert digest(tmp_path / "a.pt") != digest(tmp_path / "b.pt")


# ---- protection of the held-out towns --------------------------------------
def _config(**environment):
    data = default_config().to_dict()
    data["environment"].update(environment)
    return data


def _marl_controller():
    return {"module": "controllers.marl_team", "class_name": "MARLTeamController",
            "parameters": {"algorithm": "vdn", "checkpoint_path": "policy.pt",
                           "checkpoint_sha256": "a" * 64, "training_seed": 1}}


@pytest.mark.parametrize("town", ["Town04", "Town05"])
def test_heldout_towns_are_closed_before_the_freeze(town):
    heuristic = Milestone9Config.from_dict(_config(town=town))
    assert protocol_module.authorize_paired_run(heuristic, [(1, 0)], pilot=True) is None
    with pytest.raises(ProtocolError, match="held-out town"):
        protocol_module.authorize_paired_run(heuristic, [(1, 0)], pilot=False)
    marl = Milestone9Config.from_dict({**_config(town=town), "controller": _marl_controller()})
    for pilot in (True, False):  # not even a pilot may show a policy the test towns
        with pytest.raises(ProtocolError, match="held-out town"):
            protocol_module.authorize_paired_run(marl, [(1, 0)], pilot=pilot)


def test_refused_heldout_run_creates_no_output_and_no_simulator(short_tmp, fake_simulator, capsys):
    path = short_tmp / "config.json"
    path.write_text(json.dumps(_config(town="Town04")), encoding="utf-8")
    code = run_paired.main(["--config-json", str(path), "--run-all", "--experiment-id", "x",
                            "--results-root", str(short_tmp / "results")])
    assert code == 2 and "held-out town" in capsys.readouterr().err
    assert not (short_tmp / "results").exists() and fake_simulator == []


def test_marl_controller_parameters_are_validated():
    for change in ({"algorithm": "dqn"}, {"checkpoint_sha256": "abc"}, {"training_seed": -1},
                   {"unexpected": 1}):
        data = {**_config(), "controller": _marl_controller()}
        data["controller"]["parameters"].update(change)
        with pytest.raises(ValueError, match="MARL controller"):
            Milestone9Config.from_dict(data)


def test_paired_arms_share_the_channel_seed():
    cfg = default_config()
    seeds = {derive_v2x_seed(cfg, 7, 0, s) for s in ("learned_k", "fixed_radius_k", "random_k")}
    assert len(seeds) == 1
    assert derive_v2x_seed(cfg, 8, 0, "learned_k") not in seeds


def test_selector_training_is_limited_to_the_training_town_and_natural_sizes():
    for environment in ({"town": "Town04"}, {"group_size_control": "matched_fixed_radius"}):
        with pytest.raises(ProtocolError):
            selector_training.make_m9_episode_evaluator(
                Milestone9Config.from_dict(_config(**environment)))


# ---- the whole study -------------------------------------------------------
def _train_selectors(frozen, root):
    study.write_selector_runs(frozen, root / "m226")
    for folder in sorted(p for p in (root / "m226").iterdir() if p.is_dir()):
        assert selector_training.main([
            "--config-json", str(folder / "selector_training.json"),
            "--environment-json", str(folder / "selector_environment.json"),
            "--execute", "--resume"]) == 0


def test_complete_study_from_freeze_to_final_manifest(short_tmp, monkeypatch, fake_simulator, capsys):
    frozen = freeze_small_study(short_tmp, monkeypatch)

    # M2.26: train one selector for each frozen policy, only in Town03.
    with pytest.raises(ProtocolError, match="finish M2.26 first"):
        study.write_evaluation_runs(frozen, short_tmp / "m226", "heldout",
                                    short_tmp / "too_early", short_tmp / "results")
    _train_selectors(frozen, short_tmp)
    assert {kwargs["town"] for kwargs in fake_simulator} == {"Town03"}
    provenance = _read(short_tmp / "m226" / "vdn_s2311" / "provenance.json")
    assert provenance["evaluation_data_used"] is False
    assert provenance["selected_vector_id"] != "validation-center-0000"
    assert provenance["beats_untrained_reference"] in (True, False)
    optimizer_seeds = {
        _read(path)["optimizer_seed"] for path in (short_tmp / "m226").glob("*/selector_training.json")}
    # One selector training run per frozen policy replicate (3 protocol seeds).
    assert len(optimizer_seeds) == len(_read(frozen)["payload"]["replicates"])

    # M2.27 and M2.28: generate and run every paired experiment.
    results = short_tmp / "r"
    for stage, towns in (("development", {"Town03"}), ("heldout", {"Town04", "Town05"})):
        fake_simulator.clear()
        output = short_tmp / f"cfg_{stage}"
        made = study.write_evaluation_runs(frozen, short_tmp / "m226", stage, output, results)
        configs = sorted(output.glob("*.json"))
        n_replicates = len(_read(frozen)["payload"]["replicates"])
        # One config per (replicate, town, group_size_control); 2 controls.
        assert made["paired_experiments"] == len(configs) == n_replicates * len(towns) * 2
        assert made["carla_episodes"] == len(configs) * 2 * 3
        script = (output / "run_all.ps1").read_text(encoding="utf-8-sig")
        for path in configs:
            assert path.stem in script
            assert run_paired.main([
                "--config-json", str(path), "--experiment-id", path.stem,
                "--results-root", str(results), "--run-all", "--resume"]) == 0
        assert len(fake_simulator) == made["carla_episodes"]
        assert {kwargs["town"] for kwargs in fake_simulator} == towns
        assert {kwargs["selection_mode"] for kwargs in fake_simulator} == {
            "learned_k", "fixed_radius_k", "random_k"}
        assert {kwargs["group_size_control"] for kwargs in fake_simulator} == {
            "natural", "matched_fixed_radius"}

    summary = _read(next(results.glob("m228_vdn_s2311_T04_matched/summaries/experiment_summary.json")))
    assert summary["all_pairs_valid_for_analysis"] is True, summary["pairs"][0]["validation"]

    # Every decision records the pool, the realized size and the size cap.
    steps = _rows(next(results.glob("m228_*_matched/episodes/*__random_k_steps.csv")))
    active = [row for row in steps if row["decision_active"] == "True"]
    assert {row["cold_start"] for row in active} == {"True", "False"}
    for row in active:
        assert row["group_size_control"] == "matched_fixed_radius"
        assert int(row["selected_group_size"]) == int(row["size_cap"])
        assert int(row["selected_group_size"]) <= min(2, int(row["candidate_pool_size"]))
    # Finished agents are logged, but never counted as grouping decisions.
    assert any(row["decision_active"] == "False" and row["agent_id"] == "cav_3" for row in steps)

    # Routes of real waypoint objects are recorded, so pairs can be compared.
    episode = _read(next(results.glob("m228_*/episodes/*__learned_k.json")))
    agent = episode["initial_scenario"]["initial_state"]["cav_0"]
    assert len(agent["route"]) == agent["route_length_points"] == 6
    assert "training_provenance" not in episode["selector_provenance"]

    # M2.29: analyse. Few training seeds can never be confirmatory.
    analysis = short_tmp / "analysis"
    n_rep = len(_read(frozen)["payload"]["replicates"])
    capsys.readouterr()
    assert analyze_grouping.main([
        "--frozen", str(frozen), "--results-roots", str(results), "--output-dir", str(analysis)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["evidence"]["level"] == "exploratory"
    assert printed["verdict"]["status"] in {"exploratory_only", "not_answerable"}
    # Held-out coverage: replicates x 2 towns x 2 controls x 2 strategies.
    heldout_planned = n_rep * 2 * 2 * 2
    assert printed["coverage"]["heldout"] == {
        "planned": heldout_planned, "valid": heldout_planned, "excluded": 0, "missing": 0}
    assert printed["coverage"]["development"]["missing"] == 0
    for name in ("episodes", "paired_effects", "strategy_summary", "size_conditioned",
                 "group_size_distribution", "excluded_blocks"):
        assert (analysis / f"{name}.csv").is_file()
    # Episodes: (dev 2 controls + heldout 4 controls) x replicates x 6 each.
    assert len(_rows(analysis / "episodes.csv")) == 36 * n_rep
    assert len(list((analysis / "figures").glob("*.png"))) == 6
    matched = [row for row in _rows(analysis / "paired_effects.csv")
               if row["control"] == "matched_fixed_radius" and row["metric"] == "team_success"]
    assert matched and all(row["group_size_difference"] for row in matched)
    report = (analysis / "report.md").read_text(encoding="utf-8")
    assert f"`{printed['verdict']['status']}`" in report
    assert "Level: **exploratory**" in report

    # M2.30: the final manifest covers every result and confirms M2.24. These
    # results are outside the repository, like results on another drive.
    manifest = short_tmp / "manifest.json"
    command = ["manifest", "--frozen", str(frozen), "--folders", str(analysis),
               "--output", str(manifest)]
    assert reproducibility.main(command) == 0
    saved = _read(manifest)
    assert saved["m224_results_unchanged"] is True
    assert saved["protocol_approved_by"] == "Test Approver"
    assert saved["frozen_protocol_sha256"] == _read(frozen)["payload_sha256"]
    assert len(saved["files"]) == sum(path.is_file() for path in analysis.rglob("*"))
    report_key = str((analysis / "report.md").resolve())
    assert saved["files"][report_key] == protocol_module.content_sha256(analysis / "report.md")
    assert reproducibility.main(command) == 1  # never overwritten


def test_interrupted_analysis_inputs_are_not_turned_into_a_conclusion(
        short_tmp, monkeypatch, fake_simulator):
    frozen = freeze_small_study(short_tmp, monkeypatch)
    _train_selectors(frozen, short_tmp)
    results = short_tmp / "r"
    study.write_evaluation_runs(frozen, short_tmp / "m226", "heldout", short_tmp / "cfg", results)
    path = sorted((short_tmp / "cfg").glob("*.json"))[0]
    run_paired.main(["--config-json", str(path), "--experiment-id", path.stem,
                     "--results-root", str(results), "--run-all"])
    result = analyze_grouping.analyze([results / path.stem], frozen, short_tmp / "a1")
    assert result["verdict"]["status"] == "not_answerable"
    assert "have not been run" in result["verdict"]["reason"]

    with pytest.raises(analyze_grouping.AnalysisError, match="more than once"):
        analyze_grouping.analyze([results / path.stem] * 2, frozen, short_tmp / "a2")
    with pytest.raises(analyze_grouping.AnalysisError, match="refusing to overwrite"):
        analyze_grouping.analyze([results / path.stem], frozen, short_tmp / "a1")

    episode = next((results / path.stem / "episodes").glob("*__learned_k.json"))
    episode.write_text(episode.read_text(encoding="utf-8").replace("true", "false"), encoding="utf-8")
    with pytest.raises(analyze_grouping.AnalysisError, match="missing or was modified"):
        analyze_grouping.analyze([results / path.stem], frozen, short_tmp / "a3")


def test_study_runs_cannot_leave_the_frozen_protocol(short_tmp, monkeypatch, fake_simulator):
    frozen = freeze_small_study(short_tmp, monkeypatch)
    _train_selectors(frozen, short_tmp)
    study.write_evaluation_runs(
        frozen, short_tmp / "m226", "heldout", short_tmp / "cfg", short_tmp / "r")
    base = _read(sorted((short_tmp / "cfg").glob("*_T04_natural.json"))[0])

    def authorize(change, pairs=((2611, 0),)):
        data = json.loads(json.dumps(base))
        change(data)
        cfg = Milestone9Config.from_dict(data)
        return protocol_module.authorize_paired_run(cfg, list(pairs), pilot=False)

    assert authorize(lambda d: None) is not None
    with pytest.raises(ProtocolError, match="scenario seeds"):
        authorize(lambda d: None, pairs=((9999, 0),))
    with pytest.raises(ProtocolError, match="scenario seeds"):  # test seeds stay in test towns
        authorize(lambda d: d["environment"].update(town="Town03"))
    with pytest.raises(ProtocolError, match="episode index"):
        authorize(lambda d: None, pairs=((2611, 5),))
    with pytest.raises(ProtocolError, match="strategies"):
        authorize(lambda d: d.update(strategies=["learned_k", "random_k"]))
    with pytest.raises(ProtocolError, match="not one of the frozen policies"):
        authorize(lambda d: d["controller"]["parameters"].update(checkpoint_sha256="b" * 64))
    with pytest.raises(ProtocolError, match="not the heuristic"):
        authorize(lambda d: d.update(controller=default_config().to_dict()["controller"]))

    # A selector trained with another policy must not be used with this one.
    other = _read(short_tmp / "m226" / "vdn_s2321" / "provenance.json")
    cfg = Milestone9Config.from_dict(base)
    with pytest.raises(ProtocolError, match="different driving policy"):
        protocol_module.check_selector_provenance(
            protocol_module.load_frozen_protocol(frozen), cfg, other)

    settings_path = short_tmp / "m226" / "vdn_s2311" / "selector_training.json"
    settings = selector_training.SelectorTrainingConfig.from_dict(
        {**_read(settings_path), "generations": 9})
    environment = Milestone9Config.from_dict(
        _read(settings_path.with_name("selector_environment.json")))
    with pytest.raises(ProtocolError, match="generations"):
        selector_training.check_training_follows_protocol(settings, environment)


def test_paths_that_windows_cannot_use_are_rejected_before_running(
        short_tmp, monkeypatch, fake_simulator):
    frozen = freeze_small_study(short_tmp, monkeypatch)
    _train_selectors(frozen, short_tmp)
    with pytest.raises(ProtocolError, match="choose a shorter --results-root"):
        study.write_evaluation_runs(frozen, short_tmp / "m226", "heldout",
                                    short_tmp / "cfg", short_tmp / ("long_" * 30))
    assert not (short_tmp / "cfg").exists()
