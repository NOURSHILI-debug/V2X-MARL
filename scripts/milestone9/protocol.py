"""Check, freeze and verify the teammate-selection study protocol (M2.25).

Freezing records, before any held-out run:

- the seeds, towns, strategies, budgets and analysis rules;
- the code and training configurations (as hashes);
- the trained policy for every algorithm and training seed (as hashes);
- the person who approved them.

The paired runner and the selector trainer then refuse runs that differ from
the frozen file, and refuse analysis runs in Town04 or Town05 without one.
None of these commands contacts CARLA.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping, Optional, Sequence

from grouping.size_matched import GROUP_SIZE_CONTROLS, MATCHED_FIXED_RADIUS
from scripts.milestone9.config import MARL_ALGORITHMS, Milestone9Config
from scripts.milestone9.logging import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[2]

TRAINING_TOWN = "Town03"
HELDOUT_TOWNS: tuple[str, ...] = ("Town04", "Town05")
STRATEGIES: tuple[str, ...] = ("learned_k", "fixed_radius_k", "random_k")

# Scenario seeds already used in Town04 or Town05 by infrastructure checks
# (M2.17-M2.23). They cannot be part of a held-out test set.
USED_HELDOUT_SEEDS = frozenset({8804, 8805, 8904, 8905, 9204, 9205, 9326, 9327})

# Episode metrics the analysis understands: +1 = higher is better, -1 = lower.
METRICS: dict[str, int] = {
    "team_success": 1,
    "route_progress": 1,
    "agent_goal_fraction": 1,
    "team_reward_total": 1,
    "collision": -1,
    "timeout": -1,
}

# Changing any of these after the freeze changes what a run means, so runs stop.
RUNTIME_SOURCES: tuple[str, ...] = (
    "controllers/marl_team.py",
    "envs/carla_env.py", "envs/control.py", "envs/metrics.py", "envs/obs_builder.py",
    "envs/reward.py", "envs/reward_integration.py", "envs/safety.py",
    "envs/termination.py", "envs/towns.py", "envs/traffic_manager_ownership.py",
    "envs/v2x_adapter.py", "envs/v2x_channel.py",
    "grouping/__init__.py", "grouping/base.py", "grouping/learned_sel.py",
    "grouping/radius.py", "grouping/random_sel.py", "grouping/size_matched.py",
    "marl/carla_adapter.py", "marl/checkpoints.py", "marl/mappo.py",
    "marl/networks.py", "marl/normalization.py", "marl/qmix.py", "marl/vdn.py",
    "scripts/milestone9/config.py", "scripts/milestone9/run_paired.py",
    "scripts/milestone9/train_learned_selector.py",
    "scripts/milestone9/validate_pair.py",
)
# Code that decides how policies perceive, learn and drive. Policies must have
# been trained with exactly the version that is frozen.
BEHAVIOUR_SOURCES: tuple[str, ...] = tuple(
    rel for rel in RUNTIME_SOURCES if rel.startswith(("envs/", "grouping/", "marl/"))
)
# A change here does not affect recorded runs. The analysis reports it as a
# deviation from the frozen analysis plan instead of stopping.
ANALYSIS_SOURCES: tuple[str, ...] = ("scripts/milestone9/analyze_grouping.py",)

SELECTOR_FIELDS: tuple[str, ...] = (
    "training_seeds", "validation_seeds", "repeats_per_seed", "generations",
    "population_size", "sigma", "learning_rate", "max_retries", "min_valid_fraction",
)
_TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".csv", ".md", ".txt"}


class ProtocolError(RuntimeError):
    """A run, file or configuration does not follow the study protocol."""


# ---- hashing ---------------------------------------------------------------
def content_sha256(path: str | Path) -> str:
    """Hash a file, ignoring CRLF/LF differences in text files.

    Git converts line endings on Windows, so a raw hash of the same committed
    source file can differ between two computers.
    """
    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _payload_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _hash_sources(repo_root: Path, sources: Sequence[str]) -> dict[str, Optional[str]]:
    return {
        rel: content_sha256(repo_root / rel) if (repo_root / rel).is_file() else None
        for rel in sources
    }


def _read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProtocolError(f"{path} must contain a JSON object")
    return value


def replicate_id(algorithm: str, training_seed: int) -> str:
    """One independently trained driving policy."""
    return f"{algorithm}_s{int(training_seed)}"


# ---- checking a draft ------------------------------------------------------
def _is_seed_list(value: Any) -> bool:
    return (
        isinstance(value, list) and bool(value)
        and all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in value)
        and len(set(value)) == len(value)
    )


def check_protocol(protocol: Mapping[str, Any], *, repo_root: str | Path = REPO_ROOT) -> list[str]:
    """Return every problem found in a protocol draft (empty means it is valid)."""
    root = Path(repo_root)
    issues: list[str] = []
    sections = {}
    for name in ("policies", "grouping", "v2x", "selector_training", "evaluation", "analysis"):
        sections[name] = protocol.get(name)
        if not isinstance(sections[name], Mapping):
            issues.append(f"section '{name}' is missing")
    protocol_id = protocol.get("protocol_id")
    if not isinstance(protocol_id, str) or not protocol_id.replace("_", "").isalnum():
        issues.append("protocol_id must contain only letters, digits and underscores")
    if issues:
        return issues

    policies, grouping = sections["policies"], sections["grouping"]
    evaluation, analysis = sections["evaluation"], sections["analysis"]
    selector = sections["selector_training"]

    seeds: dict[str, Any] = {
        "policies.training_seeds": policies.get("training_seeds"),
        "selector_training.training_seeds": selector.get("training_seeds"),
        "selector_training.validation_seeds": selector.get("validation_seeds"),
        "evaluation.development_seeds": evaluation.get("development_seeds"),
        "evaluation.heldout_seeds": evaluation.get("heldout_seeds"),
    }

    algorithms = policies.get("algorithms")
    if not isinstance(algorithms, list) or not algorithms or set(algorithms) - set(MARL_ALGORITHMS):
        issues.append(f"policies.algorithms must be a non-empty subset of {list(MARL_ALGORITHMS)}")
        algorithms = []
    if policies.get("training_town") != TRAINING_TOWN:
        issues.append(f"policies.training_town must be {TRAINING_TOWN}")
    training_seeds = policies.get("training_seeds")
    if not _is_seed_list(training_seeds) or len(training_seeds) < 2:
        issues.append("policies.training_seeds needs at least two distinct seeds")
        training_seeds = []
    for algorithm in algorithms:
        rel = (policies.get("training_configs") or {}).get(algorithm)
        if not isinstance(rel, str) or not (root / rel).is_file():
            issues.append(f"policies.training_configs.{algorithm} must be an existing file")
            continue
        config = _read_json(root / rel)
        if config.get("algorithm") != algorithm or config.get("town") != TRAINING_TOWN:
            issues.append(f"{rel} must train {algorithm} in {TRAINING_TOWN}")
        if config.get("selection_mode") != policies.get("selection_mode"):
            issues.append(f"{rel} selection_mode must equal policies.selection_mode")
        # Taking the first seeds in order prevents picking the best ones later.
        if training_seeds and list(config.get("training_seeds", []))[: len(training_seeds)] != training_seeds:
            issues.append(f"policies.training_seeds must be the first training seeds of {rel}")
        for key in ("validation_seeds", "town03_evaluation_seeds"):
            name = f"policies.{key}"
            if name not in seeds:
                seeds[name] = config.get(key)
            elif seeds[name] != config.get(key):
                issues.append(f"{rel} {key} must match the other training configs")

    for name, value in seeds.items():
        if not _is_seed_list(value):
            issues.append(f"{name} must be a non-empty list of distinct non-negative integers")
    names = [name for name, value in seeds.items() if _is_seed_list(value)]
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            overlap = sorted(set(seeds[first]) & set(seeds[second]))
            if overlap:
                issues.append(f"{first} and {second} share seeds {overlap}")
    reused = sorted(set(seeds["evaluation.heldout_seeds"] or []) & USED_HELDOUT_SEEDS) \
        if _is_seed_list(seeds["evaluation.heldout_seeds"]) else []
    if reused:
        issues.append(f"evaluation.heldout_seeds were already used in held-out towns: {reused}")

    if tuple(grouping.get("strategies") or ()) != STRATEGIES:
        issues.append(f"grouping.strategies must be {list(STRATEGIES)}, in that order")
    for key, value in (("selection_k", 2), ("fixed_radius_m", 25.0), ("candidate_range_m", 50.0)):
        if grouping.get(key) != value:
            issues.append(f"grouping.{key} must be {value}")
    if set(grouping.get("group_size_controls") or ()) != set(GROUP_SIZE_CONTROLS):
        issues.append(f"grouping.group_size_controls must contain {list(GROUP_SIZE_CONTROLS)}")
    if grouping.get("primary_control") != MATCHED_FIXED_RADIUS:
        issues.append(f"grouping.primary_control must be {MATCHED_FIXED_RADIUS}")

    baseline = {"communication_range_m": 50.0, "packet_loss": 0.0, "delay_steps": 0,
                "broadcasters": "cavs_and_background"}
    if dict(sections["v2x"]) != baseline:
        issues.append(f"v2x must be the baseline channel {baseline} (decision D-022)")

    for key in (*SELECTOR_FIELDS, "optimizer_seed_base"):
        if key not in selector:
            issues.append(f"selector_training.{key} is missing")
    if evaluation.get("development_town") != TRAINING_TOWN:
        issues.append(f"evaluation.development_town must be {TRAINING_TOWN}")
    if tuple(evaluation.get("heldout_towns") or ()) != HELDOUT_TOWNS:
        issues.append(f"evaluation.heldout_towns must be {list(HELDOUT_TOWNS)}")
    episodes = evaluation.get("episodes_per_seed")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        issues.append("evaluation.episodes_per_seed must be a positive integer")

    primary_metric = analysis.get("primary_metric")
    if primary_metric not in METRICS:
        issues.append(f"analysis.primary_metric must be one of {sorted(METRICS)}")
    secondary_metric = analysis.get("secondary_metric")
    if secondary_metric not in METRICS or secondary_metric == primary_metric:
        issues.append(f"analysis.secondary_metric must be one of {sorted(METRICS)} and differ from primary_metric")
    if analysis.get("multiple_comparison_correction") != "holm":
        issues.append("analysis.multiple_comparison_correction must be 'holm'")
    numeric = {
        "alpha": lambda v: 0.0 < v < 1.0,
        "bootstrap_resamples": lambda v: v >= 1000,
        "random_seed": lambda v: v >= 0,
        "group_size_tolerance": lambda v: v > 0.0,
        "minimum_replicates_confirmatory": lambda v: v >= 5,
        "minimum_scenarios_confirmatory": lambda v: v >= 20,
    }
    for key, valid in numeric.items():
        value = analysis.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not valid(value):
            issues.append(f"analysis.{key} is missing or out of range")
    return issues


# ---- freezing --------------------------------------------------------------
def repo_path(path: Path, root: Path = REPO_ROOT) -> str:
    """Return a portable path: relative to the repository if it is inside it."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def collect_replicates(
    protocol: Mapping[str, Any], run_dirs: Sequence[str | Path], *, repo_root: str | Path = REPO_ROOT
) -> list[dict[str, Any]]:
    """Read and verify the selected policy of every algorithm and training seed."""
    root = Path(repo_root)
    runs: dict[str, tuple[Path, dict[str, Any]]] = {}
    for run_dir in run_dirs:
        directory = Path(run_dir)
        if not (directory / "provenance.json").is_file():
            raise ProtocolError(f"{directory} has no provenance.json; is it a finished training run?")
        provenance = _read_json(directory / "provenance.json")
        algorithm = str(provenance.get("algorithm"))
        if algorithm in runs:
            raise ProtocolError(f"more than one training run was given for {algorithm}")
        runs[algorithm] = (directory, provenance)

    policies = protocol["policies"]
    if set(runs) != set(policies["algorithms"]):
        raise ProtocolError(
            f"policy runs cover {sorted(runs)}, but the protocol needs {sorted(policies['algorithms'])}"
        )
    replicates = []
    for algorithm in policies["algorithms"]:
        directory, provenance = runs[algorithm]
        if provenance.get("carla_reproduced") is not True:
            raise ProtocolError(
                f"{directory} is not a verified CARLA run (status={provenance.get('status')!r})"
            )
        if provenance.get("heldout_evaluation"):
            raise ProtocolError(
                f"{directory} already evaluated the held-out towns, so it cannot be used before the freeze"
            )
        declared = _read_json(root / policies["training_configs"][algorithm])
        if provenance.get("config") != declared:
            raise ProtocolError(
                f"{directory} was not trained with {policies['training_configs'][algorithm]}"
            )
        # Otherwise policies would be tested in a different environment from
        # the one they were trained in.
        trained = (provenance.get("provenance") or {}).get("source_sha256") or {}
        current = _hash_sources(root, BEHAVIOUR_SOURCES)
        changed = sorted(rel for rel, digest in current.items() if trained.get(rel) != digest)
        if changed:
            raise ProtocolError(
                f"{directory} was trained with different environment or learning code: {changed}"
            )
        selected = provenance.get("selected_checkpoints_by_training_seed") or {}
        for seed in policies["training_seeds"]:
            entry = selected.get(str(seed))
            if not entry:
                raise ProtocolError(f"{directory} has no selected checkpoint for training seed {seed}")
            # The recorded path may use another machine's root, so the file is
            # looked up by name inside the run directory itself.
            checkpoint = directory / Path(str(entry["path"]).replace("\\", "/")).name
            if not checkpoint.is_file():
                raise ProtocolError(f"selected checkpoint is missing: {checkpoint}")
            actual = content_sha256(checkpoint)
            if actual != entry["sha256"]:
                raise ProtocolError(f"checkpoint hash does not match its provenance: {checkpoint}")
            replicates.append({
                "replicate_id": replicate_id(algorithm, seed),
                "algorithm": algorithm,
                "training_seed": int(seed),
                "checkpoint_path": repo_path(checkpoint, root),
                "checkpoint_sha256": actual,
                "validation_mean": entry.get("validation_mean"),
            })
    return replicates


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def freeze_protocol(
    protocol: Mapping[str, Any],
    *,
    approved_by: str,
    policy_runs: Sequence[str | Path],
    output: str | Path,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Write the frozen protocol. It is never overwritten."""
    root, output = Path(repo_root), Path(output)
    if not approved_by.strip():
        raise ProtocolError("freezing needs the name of the person who approved the protocol")
    if output.exists():
        raise ProtocolError(f"refusing to overwrite the frozen protocol {output}")
    issues = check_protocol(protocol, repo_root=root)
    if issues:
        raise ProtocolError("the protocol is not valid:\n- " + "\n- ".join(issues))
    sources = (*RUNTIME_SOURCES, *ANALYSIS_SOURCES)
    absent = [rel for rel, digest in _hash_sources(root, sources).items() if digest is None]
    if absent:
        raise ProtocolError(f"source files are missing: {absent}")
    configs = list(protocol["policies"]["training_configs"].values())
    try:
        revision = _git(root, "rev-parse", "HEAD")
        changed = _git(root, "status", "--porcelain", "--", *sources, *configs)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ProtocolError(f"cannot read the git state: {exc}") from exc
    if changed:
        raise ProtocolError("commit these files before freezing, so the code can be recovered:\n" + changed)
    payload = {
        "format_version": 1,
        "protocol": dict(protocol),
        "approved_by": approved_by.strip(),
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": revision,
        "training_config_sha256": {rel: content_sha256(root / rel) for rel in configs},
        "runtime_source_sha256": _hash_sources(root, RUNTIME_SOURCES),
        "analysis_source_sha256": _hash_sources(root, ANALYSIS_SOURCES),
        "replicates": collect_replicates(protocol, policy_runs, repo_root=root),
    }
    frozen = {"payload": payload, "payload_sha256": _payload_sha256(payload)}
    atomic_write_json(output, frozen)
    return frozen


# ---- verification ----------------------------------------------------------
def resolve_path(path: str | Path, repo_root: str | Path = REPO_ROOT) -> Path:
    """Resolve a stored path: absolute, or relative to the repository."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else Path(repo_root) / candidate


def load_frozen_protocol(
    path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    check_runtime: bool = True,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Load a frozen protocol, checking its integrity and (by default) the code."""
    root = Path(repo_root)
    target = resolve_path(path, root)
    if not target.is_file():
        raise ProtocolError(f"frozen protocol not found: {target}")
    frozen = _read_json(target)
    payload, digest = frozen.get("payload"), frozen.get("payload_sha256")
    if not isinstance(payload, dict) or _payload_sha256(payload) != digest:
        raise ProtocolError(f"the frozen protocol was modified after it was frozen: {target}")
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        raise ProtocolError("this run was configured for a different frozen protocol")
    if check_runtime:
        current = _hash_sources(root, RUNTIME_SOURCES)
        changed = sorted(
            rel for rel, value in payload["runtime_source_sha256"].items() if current.get(rel) != value
        )
        if changed:
            raise ProtocolError(
                f"code changed since the freeze at {payload['git_revision'][:10]}: {changed}. "
                "Check out that revision, or document the change and freeze a new protocol."
            )
    return frozen


def analysis_source_changes(
    frozen: Mapping[str, Any], *, repo_root: str | Path = REPO_ROOT
) -> list[str]:
    """Analysis files that differ from the frozen analysis plan."""
    recorded = frozen["payload"]["analysis_source_sha256"]
    current = _hash_sources(Path(repo_root), list(recorded))
    return sorted(rel for rel, value in recorded.items() if current.get(rel) != value)


def find_replicate(frozen: Mapping[str, Any], cfg: Milestone9Config) -> dict[str, Any]:
    """Return the frozen policy that this run uses."""
    if not cfg.controller.is_marl:
        raise ProtocolError("study runs must use a frozen MARL policy, not the heuristic controller")
    params = cfg.controller.parameters
    for replicate in frozen["payload"]["replicates"]:
        if (replicate["checkpoint_sha256"] == str(params["checkpoint_sha256"]).lower()
                and replicate["algorithm"] == params["algorithm"]
                and replicate["training_seed"] == params["training_seed"]):
            return replicate
    raise ProtocolError("the policy checkpoint is not one of the frozen policies")


def authorize_paired_run(
    cfg: Milestone9Config,
    pairs: Sequence[tuple[int, int]],
    *,
    pilot: bool,
    repo_root: str | Path = REPO_ROOT,
) -> Optional[dict[str, Any]]:
    """Check a paired run against the protocol before it touches CARLA.

    Without a frozen protocol, only Town03 runs and single heuristic
    infrastructure pilots are allowed. MARL policies never run in a held-out
    town before the freeze, not even as a pilot.
    """
    town = cfg.environment.town
    if cfg.frozen_protocol_path is None:
        if town in HELDOUT_TOWNS and (cfg.controller.is_marl or not pilot):
            raise ProtocolError(
                f"{town} is a held-out town. Freeze the protocol (M2.25) and use the "
                "configurations generated by scripts.milestone9.study."
            )
        return None

    frozen = load_frozen_protocol(
        cfg.frozen_protocol_path, expected_sha256=cfg.frozen_protocol_sha256, repo_root=repo_root
    )
    protocol = frozen["payload"]["protocol"]
    grouping, evaluation = protocol["grouping"], protocol["evaluation"]
    find_replicate(frozen, cfg)
    problems = []
    if tuple(cfg.strategies) != tuple(grouping["strategies"]):
        problems.append(f"strategies {list(cfg.strategies)} != {grouping['strategies']}")
    if cfg.environment.group_size_control not in grouping["group_size_controls"]:
        problems.append(f"group_size_control {cfg.environment.group_size_control!r} is not in the protocol")
    if float(cfg.environment.selection_radius_m) != float(grouping["fixed_radius_m"]):
        problems.append("selection_radius_m differs from the protocol")
    v2x = {"communication_range_m": cfg.v2x.communication_range_m, "packet_loss": cfg.v2x.packet_loss,
           "delay_steps": cfg.v2x.delay_steps, "broadcasters": cfg.v2x.broadcasters}
    if v2x != protocol["v2x"]:
        problems.append("the V2X settings differ from the protocol")
    if town == evaluation["development_town"]:
        allowed = set(evaluation["development_seeds"])
    elif town in evaluation["heldout_towns"]:
        allowed = set(evaluation["heldout_seeds"])
    else:
        allowed = set()
    unexpected = sorted({seed for seed, _ in pairs} - allowed)
    if unexpected:
        problems.append(f"scenario seeds {unexpected} are not in the protocol for {town}")
    if any(not 0 <= episode < evaluation["episodes_per_seed"] for _, episode in pairs):
        problems.append("an episode index is outside the protocol")
    if problems:
        raise ProtocolError("this run does not follow the frozen protocol:\n- " + "\n- ".join(problems))
    return frozen


def check_selector_provenance(
    frozen: Mapping[str, Any], cfg: Milestone9Config, provenance: Mapping[str, Any]
) -> None:
    """Require the learned selector to be trained under this protocol and policy."""
    trained_in = provenance.get("environment_config") or {}
    trained_with = ((trained_in.get("controller") or {}).get("parameters") or {})
    problems = []
    if trained_in.get("frozen_protocol_sha256") != frozen["payload_sha256"]:
        problems.append("it was not trained under this frozen protocol")
    if trained_with.get("checkpoint_sha256") != cfg.controller.parameters.get("checkpoint_sha256"):
        problems.append("it was trained with a different driving policy")
    if problems:
        raise ProtocolError("the learned selector cannot be used: " + "; ".join(problems))


def selector_training_settings(frozen: Mapping[str, Any], replicate: Mapping[str, Any]) -> dict[str, Any]:
    """Return the selector-training settings fixed by the protocol for one policy."""
    payload = frozen["payload"]
    section = payload["protocol"]["selector_training"]
    index = [item["replicate_id"] for item in payload["replicates"]].index(replicate["replicate_id"])
    return {
        **{key: section[key] for key in SELECTOR_FIELDS},
        # A separate optimizer stream makes each selector an independent run.
        "optimizer_seed": int(section["optimizer_seed_base"]) + index,
        # Never used for selector training; recorded as reserved.
        "evaluation_seeds": sorted(
            set(payload["protocol"]["evaluation"]["development_seeds"])
            | set(payload["protocol"]["evaluation"]["heldout_seeds"])
        ),
        "selection_k": payload["protocol"]["grouping"]["selection_k"],
    }


# ---- command line ----------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check, freeze or verify the study protocol (no CARLA).")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Check a protocol draft.")
    check.add_argument("--protocol", required=True)
    freeze = commands.add_parser("freeze", help="Freeze an approved protocol.")
    freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--policy-runs", nargs="+", required=True,
                        help="Finished M2.24b training folders, one per algorithm.")
    freeze.add_argument("--approved-by", required=True, help="Name of the person who approved it.")
    freeze.add_argument("--output", required=True)
    verify = commands.add_parser("verify", help="Verify a frozen protocol and the current code.")
    verify.add_argument("--frozen", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            issues = check_protocol(_read_json(args.protocol))
            print(json.dumps({"valid": not issues, "issues": issues}, indent=2))
            return 0 if not issues else 1
        if args.command == "freeze":
            frozen = freeze_protocol(
                _read_json(args.protocol), approved_by=args.approved_by,
                policy_runs=args.policy_runs, output=args.output,
            )
            print(json.dumps({
                "frozen_protocol": args.output,
                "payload_sha256": frozen["payload_sha256"],
                "policies": [item["replicate_id"] for item in frozen["payload"]["replicates"]],
            }, indent=2))
            return 0
        frozen = load_frozen_protocol(args.frozen)
        print(json.dumps({
            "verified": True,
            "payload_sha256": frozen["payload_sha256"],
            "approved_by": frozen["payload"]["approved_by"],
            "changed_analysis_files": analysis_source_changes(frozen),
        }, indent=2))
        return 0
    except ProtocolError as exc:
        print(f"Protocol error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
