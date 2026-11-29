"""Offline episodic evolution-strategy harness for the M9 learned selector.

The CLI is dry-run only. Actual episode execution is provided to ``train`` as
an evaluator callback so CARLA cannot be launched accidentally from this module.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from grouping import LearnedSelector
from scripts.milestone9.config import Milestone9Config, default_config


@dataclass(frozen=True)
class SelectorTrainingConfig:
    training_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    evaluation_seeds: tuple[int, ...]
    repeats_per_seed: int = 1
    generations: int = 10
    population_size: int = 8
    sigma: float = 0.1
    learning_rate: float = 0.05
    optimizer_seed: int = 1234
    max_retries: int = 1
    min_valid_fraction: float = 0.8
    selection_k: int = 2
    checkpoint_path: str = "results/milestone9/learned_selector.npz"
    trace_path: str = "results/milestone9/learned_selector_training.jsonl"
    provenance_path: str = "results/milestone9/learned_selector_provenance.json"

    def validate(self) -> "SelectorTrainingConfig":
        partitions = {
            "training": set(self.training_seeds),
            "validation": set(self.validation_seeds),
            "evaluation": set(self.evaluation_seeds),
        }
        if any(not values for values in partitions.values()):
            raise ValueError("training, validation, and evaluation seed partitions must be non-empty")
        if (partitions["training"] & partitions["validation"] or
                partitions["training"] & partitions["evaluation"] or
                partitions["validation"] & partitions["evaluation"]):
            raise ValueError("training, validation, and evaluation seeds must be disjoint")
        for name, values in partitions.items():
            if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in values):
                raise ValueError(f"{name} seeds must be non-negative integers")
            if len(values) != len(getattr(self, f"{name}_seeds")):
                raise ValueError(f"{name} seeds must not contain duplicates")
        if self.repeats_per_seed < 1 or self.generations < 1 or self.population_size < 2:
            raise ValueError("repeats/generations must be positive and population_size >= 2")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if not 0.0 < self.min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in (0, 1]")
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.selection_k != 2:
            raise ValueError("selection_k must remain 2 for the frozen M9 protocol")
        if len(set((self.checkpoint_path, self.trace_path, self.provenance_path))) != 3:
            raise ValueError("checkpoint, trace, and provenance paths must be distinct")
        return self

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SelectorTrainingConfig":
        return cls(
            training_seeds=tuple(payload["training_seeds"]),
            validation_seeds=tuple(payload["validation_seeds"]),
            evaluation_seeds=tuple(payload["evaluation_seeds"]),
            **{key: value for key, value in payload.items() if key not in {
                "training_seeds", "validation_seeds", "evaluation_seeds"
            }},
        ).validate()


def aggregate_returns(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize successful complete episodes and retain explicit exclusions."""
    finals: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    for index, row in enumerate(results):
        key = (row.get("seed", index), row.get("repeat", 0))
        finals[key] = row  # a later retry replaces the earlier failed attempt
    final_rows = list(finals.values())
    valid = [float(row["team_reward_total"]) for row in final_rows
             if row.get("status") == "success" and row.get("complete") is True
             and _finite(row.get("team_reward_total"))]
    excluded = [dict(row) for row in final_rows if not (
        row.get("status") == "success" and row.get("complete") is True
        and _finite(row.get("team_reward_total"))
    )]
    return {
        "mean": float(np.mean(valid)) if valid else None,
        "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else (0.0 if valid else None),
        "valid_episode_count": len(valid),
        "requested_episode_count": len(final_rows),
        "attempt_count": len(results),
        "exclusions": excluded,
    }


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _config_digest(config: SelectorTrainingConfig, evaluator_metadata: Mapping[str, Any] | None = None) -> str:
    raw = json.dumps({"training": asdict(config), "evaluator": dict(evaluator_metadata or {})},
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _write_json_integrity(path: Path, payload: Mapping[str, Any]) -> None:
    body = dict(payload)
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    body["state_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")


def _validate_resume_state(saved: Mapping[str, Any], config_hash: str) -> None:
    body = dict(saved)
    digest = body.pop("state_sha256", None)
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    actual = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != actual:
        raise ValueError("resume state integrity hash mismatch")
    if saved.get("config_sha256") != config_hash:
        raise ValueError("resume state config hash mismatch")


def _evaluate_vector(
    weights: np.ndarray,
    *,
    seeds: Sequence[int],
    split: str,
    config: SelectorTrainingConfig,
    evaluator: Callable[..., Mapping[str, Any]],
    step: int,
    vector_id: str,
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    records = []
    for seed in seeds:
        for repeat in range(config.repeats_per_seed):
            attempt = 0
            while True:
                try:
                    outcome = dict(evaluator(
                        weights=weights.copy(), seed=int(seed), repeat=repeat,
                        attempt=attempt, split=split, step=step,
                        vector_id=vector_id, selection_k=config.selection_k,
                    ))
                except Exception as exc:  # bounded retry handles environment/evaluator failures
                    outcome = {"status": "failed", "complete": False,
                               "failure_reason": f"{type(exc).__name__}: {exc}"}
                outcome.update({"seed": int(seed), "repeat": repeat, "attempt": attempt,
                               "split": split, "step": step, "vector_id": vector_id,
                               "selection_k": config.selection_k,
                               "weights": np.asarray(weights, dtype=np.float64).tolist()})
                trace.append(outcome)
                records.append(outcome)
                if (outcome.get("status") == "success" and outcome.get("complete") is True
                        and _finite(outcome.get("team_reward_total"))):
                    break
                if attempt >= config.max_retries:
                    break
                attempt += 1
    summary = aggregate_returns(records)
    minimum = math.ceil(len(seeds) * config.repeats_per_seed * config.min_valid_fraction)
    summary["eligible_for_update"] = summary["valid_episode_count"] >= minimum
    return summary


def train(
    config: SelectorTrainingConfig,
    evaluator: Callable[..., Mapping[str, Any]],
    *,
    resume_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run seeded ES using training returns; validation selects saved centers only.

    Evaluator contract: return status, complete, team_reward_total, and optional
    details. Evaluation seeds are intentionally absent from this API.
    """
    config.validate()
    for output_path in (config.checkpoint_path, config.provenance_path, config.trace_path):
        if Path(output_path).exists() and not (
            output_path == config.trace_path and resume_path is not None and Path(resume_path).exists()
        ):
            raise FileExistsError(f"refusing to overwrite existing training output: {output_path}")
    evaluator_metadata = dict(getattr(evaluator, "training_metadata", {}))
    config_hash = _config_digest(config, evaluator_metadata)
    rng = np.random.default_rng(config.optimizer_seed)
    center = np.zeros(LearnedSelector.feature_dim, dtype=np.float64)
    start_generation = 0
    centers: list[np.ndarray] = [center.copy()]
    generation_records: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    if resume_path is not None and Path(resume_path).exists():
        saved = json.loads(Path(resume_path).read_text(encoding="utf-8"))
        _validate_resume_state(saved, config_hash)
        if saved.get("feature_dim") != LearnedSelector.feature_dim or saved.get("selection_k") != config.selection_k:
            raise ValueError("resume state feature or group-size contract mismatch")
        center = np.asarray(saved["center"], dtype=np.float64)
        if center.shape != (LearnedSelector.feature_dim,) or not np.all(np.isfinite(center)):
            raise ValueError("resume center is invalid")
        rng.bit_generator.state = saved["rng_state"]
        start_generation = int(saved["next_generation"])
        centers = [np.asarray(row, dtype=np.float64) for row in saved.get("centers", [center.tolist()])]
        if (not centers or any(row.shape != (LearnedSelector.feature_dim,) or not np.all(np.isfinite(row))
                              for row in centers) or not np.array_equal(centers[-1], center)):
            raise ValueError("resume center history is invalid")
        generation_records = list(saved.get("generation_records", []))
        trace = list(saved.get("trace", []))
    pair_count = config.population_size // 2
    for generation in range(start_generation, config.generations):
        perturbations = rng.normal(size=(pair_count, LearnedSelector.feature_dim))
        population = []
        for pair_index, epsilon in enumerate(perturbations):
            population.extend((center + config.sigma * epsilon, center - config.sigma * epsilon))
        if config.population_size % 2:
            population.append(center.copy())
        scores, utilities = [], []
        for index, weights in enumerate(population):
            vector_id = f"g{generation:04d}-v{index:04d}"
            summary = _evaluate_vector(
                weights, seeds=config.training_seeds, split="training", config=config,
                evaluator=evaluator, step=generation, vector_id=vector_id, trace=trace,
            )
            generation_records.append({"generation": generation, "vector_id": vector_id,
                                       "weights": weights.tolist(), "split": "training", **summary})
            scores.append(summary["mean"] if summary["eligible_for_update"] else None)
        valid_indices = [i for i, score in enumerate(scores) if score is not None]
        if len(valid_indices) < 2:
            raise RuntimeError(f"generation {generation} has fewer than two eligible vectors")
        ranked = sorted(valid_indices, key=lambda i: (scores[i], -i))
        ranks = np.zeros(len(population), dtype=np.float64)
        for rank, idx in enumerate(ranked):
            ranks[idx] = (rank / max(1, len(ranked) - 1)) - 0.5
        utilities = ranks
        gradient = np.zeros_like(center)
        for idx, weights in enumerate(population):
            if idx in valid_indices:
                gradient += utilities[idx] * (weights - center) / config.sigma
        gradient /= len(valid_indices)
        center = center + config.learning_rate * gradient
        centers.append(center.copy())
        state = {
            "version": 1, "config_sha256": config_hash,
            "feature_dim": LearnedSelector.feature_dim, "selection_k": config.selection_k,
            "center": center.tolist(), "next_generation": generation + 1,
            "rng_state": rng.bit_generator.state,
            "centers": [row.tolist() for row in centers],
            "generation_records": generation_records,
            "trace": trace,
        }
        if resume_path is not None:
            _write_json_integrity(Path(resume_path), state)

    # Validation is used only to select among the initial and generation centers.
    validation_results = []
    best = None
    for index, weights in enumerate(centers):
        vector_id = f"validation-center-{index:04d}"
        summary = _evaluate_vector(
            weights, seeds=config.validation_seeds, split="validation", config=config,
            evaluator=evaluator, step=index, vector_id=vector_id, trace=trace,
        )
        record = {"vector_id": vector_id, "weights": weights.tolist(), **summary}
        validation_results.append(record)
        if summary["eligible_for_update"] and (best is None or summary["mean"] > best["validation_mean"]):
            best = {"weights": weights.copy(), "validation_mean": summary["mean"],
                    "validation_summary": summary, "selected_vector_id": vector_id}
    if best is None:
        raise RuntimeError("no validation candidate met the predeclared valid-episode threshold")

    selector = LearnedSelector().load_state_dict({
        "version": 1, "feature_dim": LearnedSelector.feature_dim,
        "l2": 1e-6, "weights": best["weights"], "bias": 0.0,
    })
    checkpoint = Path(config.checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    selector.save(checkpoint)
    provenance = {
        "status": "trained", "training_method": "seeded_rank_weighted_evolution_strategy",
        "evaluation_data_used": False, "config_sha256": config_hash,
        "environment_config": evaluator_metadata,
        "training_seeds": list(config.training_seeds),
        "validation_seeds": list(config.validation_seeds),
        "evaluation_seeds_reserved_unused": list(config.evaluation_seeds),
        "selected_vector_id": best["selected_vector_id"],
        "selected_validation_summary": best["validation_summary"],
        "validation_selection_rule": "highest_mean_complete_episode_team_reward_total_among_generation_centers",
        "selection_k": config.selection_k, "feature_dim": LearnedSelector.feature_dim,
        "generations": config.generations, "population_size": config.population_size,
        "repeats_per_seed": config.repeats_per_seed, "max_retries": config.max_retries,
        "training_generations": generation_records,
        "validation_candidates": validation_results,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "optimizer_seed": config.optimizer_seed,
    }
    provenance_path = Path(config.provenance_path)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    trace_path = Path(config.trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("".join(json.dumps(record, sort_keys=True, default=str) + "\n"
                                           for record in trace), encoding="utf-8")
    return {"checkpoint_path": str(checkpoint), "provenance_path": str(provenance_path),
            "trace_path": str(trace_path), "selected_vector_id": best["selected_vector_id"],
            "validation_summary": best["validation_summary"], "evaluation_data_used": False}


def make_m9_episode_evaluator(
    environment_config: Milestone9Config | None = None,
    *,
    experiment_prefix: str = "selector_es_training",
) -> Callable[..., Mapping[str, Any]]:
    """Build an opt-in evaluator adapter; merely creating it does not start CARLA.

    Calling the returned function runs one complete learned_k episode using an
    in-memory weight vector and the existing M9 runner/reward path.
    """
    cfg = (environment_config or default_config()).validate()
    if cfg.environment.selection_k != 2:
        raise ValueError("training adapter requires the frozen M9 k=2 setting")

    def evaluate(*, weights, seed, repeat, attempt, split, step, vector_id, selection_k):
        if split == "evaluation":
            raise ValueError("the optimizer adapter does not accept evaluation episodes")
        if selection_k != cfg.environment.selection_k:
            raise ValueError("training selection_k differs from M9 environment config")
        from scripts.milestone9.run_paired import build_controller, run_episode

        selector = LearnedSelector().load_state_dict({
            "version": 1, "feature_dim": LearnedSelector.feature_dim,
            "l2": 1e-6, "weights": np.asarray(weights, dtype=np.float64), "bias": 0.0,
        })
        episode_index = int(repeat) * (1 + 1000) + int(attempt)
        record = run_episode(
            cfg, experiment_id=f"{experiment_prefix}_{split}_{step}_{vector_id}",
            scenario_seed=int(seed), episode_index=episode_index, strategy="learned_k",
            controller=build_controller(cfg), learned_selector_override=selector,
        )
        complete = record.get("execution_status") == "success" and bool((record.get("termination") or {}).get("ended"))
        metrics = record.get("team_metrics") or {}
        return {
            "status": "success" if complete else "failed",
            "complete": complete,
            "team_reward_total": metrics.get("team_reward_total"),
            "ending_reason": (record.get("termination") or {}).get("ending_reason"),
            "episode_id": record.get("episode_id"),
            "failure_reason": record.get("failure_reason"),
        }

    evaluate.training_metadata = cfg.to_dict()
    return evaluate


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate/dry-run learned selector training config; never launches CARLA.")
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--dry-run", action="store_true", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = SelectorTrainingConfig.from_dict(json.loads(Path(args.config_json).read_text(encoding="utf-8")))
    print(json.dumps({"config": asdict(config), "feature_dim": LearnedSelector.feature_dim,
                      "selection_k": config.selection_k, "generations": config.generations,
                      "episodes_per_vector": len(config.training_seeds) * config.repeats_per_seed,
                      "note": "dry-run only; no evaluator called and no CARLA launched"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
