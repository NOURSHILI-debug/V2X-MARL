"""Training-only schema and deterministic utilities for learned selector data.

This module does not launch CARLA or create labels from evaluation traces.
Counterfactual returns must be supplied by a collector that can replay the same
training state under controlled randomness with and without one candidate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = 1
TARGET_DEFINITION = "marginal_team_return_with_candidate_minus_without_candidate"
EVALUATION_SPLIT_NAMES = frozenset({"evaluation", "eval", "test", "validation"})
PAIR_RECEIPT_REQUIRED = (
    "with_run_id", "without_run_id", "initial_state_sha256", "scenario_sha256",
    "controller_sha256", "controlled_randomness_sha256", "fixed_horizon_steps",
    "with_horizon_steps", "without_horizon_steps", "team_reward_source",
    "evaluation_data_used",
)


def validate_pair_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Validate integrity claims supplied by a real matched-rollout backend.

    This validates declarations and identifiers; it cannot prove CARLA state
    restoration or control hidden engine/Traffic Manager randomness.
    """
    missing = [key for key in PAIR_RECEIPT_REQUIRED if key not in receipt]
    if missing:
        raise ValueError(f"paired rollout receipt missing fields: {', '.join(missing)}")
    if receipt["evaluation_data_used"] is not False:
        raise ValueError("evaluation data cannot be used for selector training")
    if not all(receipt[key] for key in (
        "with_run_id", "without_run_id", "initial_state_sha256", "scenario_sha256",
        "controller_sha256", "controlled_randomness_sha256", "team_reward_source",
    )):
        raise ValueError("paired rollout receipt identifiers and digests must be non-empty")
    with_steps = int(receipt["with_horizon_steps"])
    without_steps = int(receipt["without_horizon_steps"])
    fixed_steps = int(receipt["fixed_horizon_steps"])
    if fixed_steps < 1 or with_steps != fixed_steps or without_steps != fixed_steps:
        raise ValueError("both rollouts must complete the declared fixed horizon")
    if receipt["with_run_id"] == receipt["without_run_id"]:
        raise ValueError("with/without candidate rollouts must have distinct run identities")
    if receipt["team_reward_source"] != "env_step_info.team_reward":
        raise ValueError("team returns must be accumulated from unchanged env step info")
    return dict(receipt)


def marginal_team_return(with_candidate: float, without_candidate: float) -> float:
    """Return the paired marginal team return, validating finite scalar inputs."""
    values = (float(with_candidate), float(without_candidate))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("counterfactual team returns must be finite")
    return values[0] - values[1]


@dataclass(frozen=True)
class CandidateUtilityRecord:
    scenario_id: str
    scenario_seed: int
    episode_index: int
    training_state_id: str
    timestep: int
    ego_id: str
    candidate_id: str
    candidate_features: Mapping[str, float]
    with_candidate_team_return: float
    without_candidate_team_return: float
    target: float
    target_definition: str
    source_episode: str
    split: str
    controller_id: str
    randomness_id: str
    pair_receipt: Mapping[str, Any]
    evaluation_data_used: bool = False


def make_record(
    *,
    scenario_id: str,
    scenario_seed: int,
    episode_index: int,
    training_state_id: str,
    timestep: int,
    ego_id: str,
    candidate: Mapping[str, Any],
    with_candidate_team_return: float,
    without_candidate_team_return: float,
    source_episode: str,
    split: str,
    controller_id: str,
    randomness_id: str,
    pair_receipt: Mapping[str, Any],
    evaluation_data_used: bool = False,
) -> CandidateUtilityRecord:
    """Build one validated candidate label from paired training rollouts."""
    if evaluation_data_used or str(split).lower() in EVALUATION_SPLIT_NAMES:
        raise ValueError("evaluation data cannot be used for selector training")
    if not source_episode or not training_state_id or not randomness_id:
        raise ValueError("source episode, training state, and randomness identity are required")
    validated_receipt = validate_pair_receipt(pair_receipt)
    if randomness_id != validated_receipt["controlled_randomness_sha256"]:
        raise ValueError("randomness identity must match the paired rollout receipt")
    try:
        features = {key: float(candidate[key]) for key in ("x", "y", "vx", "vy", "yaw")}
        features["actor_id"] = candidate["actor_id"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("candidate requires actor_id and numeric x/y/vx/vy/yaw") from exc
    if not all(math.isfinite(value) for key, value in features.items() if key != "actor_id"):
        raise ValueError("candidate features must be finite")
    with_return = float(with_candidate_team_return)
    without_return = float(without_candidate_team_return)
    target = marginal_team_return(with_return, without_return)
    if min(int(scenario_seed), int(episode_index), int(timestep)) < 0:
        raise ValueError("seed, episode index, and timestep must be non-negative")
    return CandidateUtilityRecord(
        scenario_id=str(scenario_id), scenario_seed=int(scenario_seed),
        episode_index=int(episode_index), training_state_id=str(training_state_id),
        timestep=int(timestep), ego_id=str(ego_id), candidate_id=str(candidate["actor_id"]),
        candidate_features=features, with_candidate_team_return=with_return,
        without_candidate_team_return=without_return, target=target,
        target_definition=TARGET_DEFINITION, source_episode=str(source_episode),
        split=str(split), controller_id=str(controller_id), randomness_id=str(randomness_id),
        pair_receipt=validated_receipt,
        evaluation_data_used=False,
    )


class SelectorTrainingDataset:
    """Append-only JSONL writer with split and evaluation leakage guards."""

    def __init__(self, path: str | Path, *, training_seeds: Iterable[int], evaluation_seeds: Iterable[int]):
        self.path = Path(path)
        self.training_seeds = frozenset(int(seed) for seed in training_seeds)
        self.evaluation_seeds = frozenset(int(seed) for seed in evaluation_seeds)
        if not self.training_seeds:
            raise ValueError("training_seeds must not be empty")
        overlap = self.training_seeds & self.evaluation_seeds
        if overlap:
            raise ValueError(f"training and evaluation seeds overlap: {sorted(overlap)}")
        self._records: list[CandidateUtilityRecord] = []

    def add(self, record: CandidateUtilityRecord) -> None:
        if record.evaluation_data_used or record.split.lower() in EVALUATION_SPLIT_NAMES:
            raise ValueError("evaluation data cannot be added to selector training dataset")
        if record.scenario_seed not in self.training_seeds:
            raise ValueError("record seed is outside the frozen training-seed set")
        if record.scenario_seed in self.evaluation_seeds:
            raise ValueError("evaluation seed cannot enter selector training data")
        if not math.isclose(record.target, marginal_team_return(
            record.with_candidate_team_return, record.without_candidate_team_return
        ), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("record target does not match its paired returns")
        self._records.append(record)

    def write(self, provenance: Mapping[str, Any]) -> dict[str, Any]:
        """Persist records and a sidecar manifest; caller supplies collector provenance."""
        required = ("collector", "controller", "scenario_source", "randomness_control", "created_utc")
        if any(not provenance.get(field) for field in required):
            raise ValueError(f"provenance must include {', '.join(required)}")
        if provenance.get("evaluation_data_used") is not False:
            raise ValueError("provenance must explicitly set evaluation_data_used=false")
        if not self._records:
            raise ValueError("cannot write an empty selector dataset")
        if any(record.scenario_seed not in self.training_seeds for record in self._records):
            raise ValueError("dataset contains a record outside the frozen training-seed set")
        if any(record.controller_id != str(provenance["controller"]) for record in self._records):
            raise ValueError("record controller identity differs from dataset provenance")
        if any(record.randomness_id != str(provenance["randomness_control"]) for record in self._records):
            raise ValueError("record randomness identity differs from dataset provenance")
        if any(record.evaluation_data_used for record in self._records):
            raise ValueError("dataset contains evaluation data")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="\n") as stream:
            for record in self._records:
                payload = {"schema_version": SCHEMA_VERSION, **asdict(record)}
                stream.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "target_definition": TARGET_DEFINITION,
            "record_count": len(self._records),
            "training_seeds": sorted(self.training_seeds),
            "evaluation_seeds": sorted(self.evaluation_seeds),
            "dataset_path": str(self.path.resolve()),
            "dataset_sha256": digest,
            "evaluation_data_used": False,
            "provenance": dict(provenance),
        }
        manifest_path = self.path.with_suffix(self.path.suffix + ".provenance.json")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest


def collect_training_state(
    *,
    scenario: Mapping[str, Any],
    state: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    paired_team_returns: Mapping[Any, tuple[float, float]],
    source_episode: str,
    split: str,
    controller_id: str,
    randomness_id: str,
    pair_receipt: Mapping[str, Any],
    dataset: SelectorTrainingDataset,
) -> list[CandidateUtilityRecord]:
    """Convert externally collected matched returns into deterministic rows."""
    seed = int(scenario["scenario_seed"])
    records = []
    ordered = sorted(candidates, key=lambda candidate: (str(candidate.get("actor_id")),))
    for candidate in ordered:
        actor_id = candidate.get("actor_id")
        if actor_id not in paired_team_returns:
            raise ValueError(f"missing paired counterfactual returns for candidate {actor_id!r}")
        with_return, without_return = paired_team_returns[actor_id]
        record = make_record(
            scenario_id=str(scenario["scenario_id"]), scenario_seed=seed,
            episode_index=int(scenario["episode_index"]),
            training_state_id=str(state["state_id"]), timestep=int(state["timestep"]),
            ego_id=str(state["ego_id"]), candidate=candidate,
            with_candidate_team_return=with_return,
            without_candidate_team_return=without_return,
            source_episode=source_episode, split=split, controller_id=controller_id,
            randomness_id=randomness_id,
            pair_receipt=pair_receipt,
            evaluation_data_used=bool(scenario.get("evaluation_data_used", False)),
        )
        dataset.add(record)
        records.append(record)
    return records


__all__ = [
    "CandidateUtilityRecord", "SCHEMA_VERSION", "SelectorTrainingDataset",
    "TARGET_DEFINITION", "collect_training_state", "make_record", "marginal_team_return",
    "validate_pair_receipt",
]
