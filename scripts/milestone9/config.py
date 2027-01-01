"""Central, validated configuration for Milestone 9 paired experiments.

Additive infrastructure only. Does not modify environment contracts, rewards,
termination semantics, observation layout, V2X channel implementation, or MARL
algorithms.

Seed policy (explicit, never silently shared across subsystems):
- scenario_seed: controls environment/spawn/route/Traffic Manager scenario setup
  (passed to env/runner as the episode scenario seed).
- selection_seed: controls random-k teammate selection RNG only.
- v2x_seed: controls V2X channel RNG only (relevant if stochastic V2X enabled).

For each paired episode, scenario_seed and v2x_seed are identical across
strategies, so every arm starts from the same scenario and channel randomness.
Selection seeds are explicit and reproducible per episode/strategy.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from grouping.size_matched import GROUP_SIZE_CONTROLS, MATCHED_FIXED_RADIUS, NATURAL

SCENARIO_SEEDS_DEFAULT: tuple[int, ...] = (7, 17, 27, 37, 47)
STRATEGIES_DEFAULT: tuple[str, ...] = ("nearest_k", "random_k")
SUPPORTED_STRATEGIES: frozenset[str] = frozenset(("nearest_k", "random_k", "learned_k", "fixed_radius_k"))
TM_EXPERIMENT_PORT_MIN = 18000
TM_EXPERIMENT_PORT_MAX = 18999

CONTROLLER_MODULE = "controllers.observation_heuristic"
CONTROLLER_CLASS = "ObservationHeuristicController"
# A frozen VDN, QMIX or MAPPO checkpoint that drives in every paired arm.
MARL_CONTROLLER_MODULE = "controllers.marl_team"
MARL_CONTROLLER_CLASS = "MARLTeamController"
MARL_ALGORITHMS: tuple[str, ...] = ("vdn", "qmix", "mappo")


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdefABCDEF" for char in value)
    )


def _validate_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _validate_float_range(name: str, value: Any, *, low: float, high: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number in [{low}, {high}]") from None
    if not (low <= v <= high):
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    return v


def stable_seed(*parts: Any, modulo: int = 2**31 - 1) -> int:
    """Deterministically derive a non-negative seed from arbitrary parts.

    Uses SHA-256 over a canonical JSON encoding for stability across runs.
    """
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % int(modulo)


OBS_DIM_BASELINE = 56
OBS_DIM_ROAD = 60


@dataclass(frozen=True)
class EnvironmentConfig:
    town: str = "Town03"
    n_agents: int = 4
    spawn_mode: str = "cluster"
    spawn_cluster_max_distance_m: float = 45.0
    candidate_source: str = "v2x"
    candidate_radius_m: float = 50.0
    selection_k: int = 2
    selection_radius_m: float = 25.0
    # "natural" or "matched_fixed_radius"; see grouping.size_matched.
    group_size_control: str = NATURAL
    max_steps: int = 300  # decision steps (5 Hz), 60 s baseline
    sim_hz: int = 20
    decision_hz: int = 5
    obs_profile: str = "baseline"
    obs_dim: int = OBS_DIM_BASELINE
    n_actions: int = 6
    max_candidates: int = 6
    # Background traffic (D6): number of non-learning vehicles spawned per
    # episode and the exclusion radius around CAV starts.
    traffic_density: int = 0
    traffic_exclusion_radius_m: float = 15.0

    def validate(self) -> "EnvironmentConfig":
        if self.town not in ("Town03", "Town04", "Town05"):
            raise ValueError("environment.town must be one of Town03, Town04, Town05")
        if self.n_agents != 4:
            raise ValueError("environment.n_agents must be 4")
        if self.spawn_mode != "cluster":
            raise ValueError("environment.spawn_mode must be 'cluster'")
        if float(self.spawn_cluster_max_distance_m) != 45.0:
            raise ValueError("environment.spawn_cluster_max_distance_m must be 45.0")
        if self.candidate_source != "v2x":
            raise ValueError("environment.candidate_source must be 'v2x'")
        if float(self.candidate_radius_m) != 50.0:
            raise ValueError("environment.candidate_radius_m must be 50.0 (existing)")
        _validate_positive_int("environment.selection_k", self.selection_k)
        if self.selection_k != 2:
            raise ValueError("environment.selection_k must be 2")
        if not (0.0 < float(self.selection_radius_m) < float(self.candidate_radius_m)):
            raise ValueError("environment.selection_radius_m must be > 0 and below candidate_radius_m")
        if self.group_size_control not in GROUP_SIZE_CONTROLS:
            raise ValueError(
                f"environment.group_size_control must be one of {GROUP_SIZE_CONTROLS}"
            )
        if self.group_size_control == MATCHED_FIXED_RADIUS and float(self.selection_radius_m) != 25.0:
            raise ValueError("matched_fixed_radius requires environment.selection_radius_m=25.0")
        _validate_positive_int("environment.max_steps", self.max_steps)
        if self.max_steps != 300:
            raise ValueError("environment.max_steps must be 300 for baseline protocol")
        if self.sim_hz != 20 or self.decision_hz != 5:
            raise ValueError("environment.sim_hz/decision_hz must be 20/5")
        # obs_dim profile-dependent: 56 for baseline, 60 for road.
        if self.obs_dim not in (OBS_DIM_BASELINE, OBS_DIM_ROAD):
            raise ValueError(f"environment.obs_dim must be {OBS_DIM_BASELINE} (baseline) or {OBS_DIM_ROAD} (road), got {self.obs_dim}")
        if self.obs_profile not in ("baseline", "road"):
            raise ValueError(f"environment.obs_profile must be 'baseline' or 'road', got {self.obs_profile}")
        # When road profile is selected, obs_dim must be 60.
        if self.obs_profile == "road" and self.obs_dim != OBS_DIM_ROAD:
            raise ValueError("obs_dim must be 60 when obs_profile is 'road'")
        # When baseline profile is selected, obs_dim must be 56.
        if self.obs_profile == "baseline" and self.obs_dim != OBS_DIM_BASELINE:
            raise ValueError("obs_dim must be 56 when obs_profile is 'baseline'")
        if self.n_actions != 6 or self.max_candidates != 6:
            raise ValueError("action/candidate contract must remain 6/6")
        _validate_positive_int("environment.traffic_density", self.traffic_density, minimum=0)
        if float(self.traffic_exclusion_radius_m) <= 0.0:
            raise ValueError("environment.traffic_exclusion_radius_m must be > 0")
        return self


@dataclass(frozen=True)
class V2XExperimentConfig:
    communication_range_m: float = 50.0
    packet_loss: float = 0.0
    delay_steps: int = 0
    broadcasters: str = "cavs_and_background"

    def validate(self) -> "V2XExperimentConfig":
        if float(self.communication_range_m) != 50.0:
            raise ValueError("v2x.communication_range_m must be 50.0")
        loss = _validate_float_range("v2x.packet_loss", self.packet_loss, low=0.0, high=1.0)
        if loss != 0.0:
            raise ValueError("v2x.packet_loss must be 0.0 for this milestone config")
        _validate_non_negative_int("v2x.delay_steps", self.delay_steps)
        if self.delay_steps != 0:
            raise ValueError("v2x.delay_steps must be 0 for this milestone config")
        if self.broadcasters != "cavs_and_background":
            raise ValueError("v2x.broadcasters must be 'cavs_and_background'")
        return self


@dataclass(frozen=True)
class ControllerConfig:
    module: str = CONTROLLER_MODULE
    class_name: str = CONTROLLER_CLASS
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> "ControllerConfig":
        supported = (
            (CONTROLLER_MODULE, CONTROLLER_CLASS),
            (MARL_CONTROLLER_MODULE, MARL_CONTROLLER_CLASS),
        )
        if (self.module, self.class_name) not in supported:
            raise ValueError(
                "controller must be one of: "
                + ", ".join(f"{module}.{name}" for module, name in supported)
            )
        if self.parameters is None or not isinstance(self.parameters, Mapping):
            raise ValueError("controller.parameters must be a mapping")
        if self.is_marl:
            self._validate_marl_parameters()
        # Parameters must be identical for both strategies (enforced by single config).
        return self

    @property
    def is_marl(self) -> bool:
        return (self.module, self.class_name) == (MARL_CONTROLLER_MODULE, MARL_CONTROLLER_CLASS)

    def _validate_marl_parameters(self) -> None:
        params = self.parameters
        required = {"algorithm", "checkpoint_path", "checkpoint_sha256", "training_seed"}
        missing = sorted(required - set(params))
        unknown = sorted(set(params) - required - {"device"})
        if missing or unknown:
            raise ValueError(f"MARL controller parameters: missing={missing}, unknown={unknown}")
        if params["algorithm"] not in MARL_ALGORITHMS:
            raise ValueError(f"MARL controller algorithm must be one of {MARL_ALGORITHMS}")
        if not isinstance(params["checkpoint_path"], str) or not params["checkpoint_path"].strip():
            raise ValueError("MARL controller checkpoint_path must be a non-empty string")
        if not is_sha256(params["checkpoint_sha256"]):
            raise ValueError("MARL controller checkpoint_sha256 must be a SHA-256 hex digest")
        _validate_non_negative_int("MARL controller training_seed", params["training_seed"])

    def identity(self) -> Dict[str, Any]:
        return {
            "module": self.module,
            "class": self.class_name,
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True)
class LearnedSelectorConfig:
    """Frozen learned-selector inputs required for a CARLA evaluation run.

    Paths are deliberately explicit rather than inferred from a newest-file
    convention.  Hash verification is performed by the runner before a CARLA
    environment is created.
    """

    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    provenance_path: Optional[str] = None
    provenance_sha256: Optional[str] = None

    def validate(self, *, required: bool) -> "LearnedSelectorConfig":
        values = {
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "provenance_path": self.provenance_path,
            "provenance_sha256": self.provenance_sha256,
        }
        if required and any(not isinstance(value, str) or not value.strip() for value in values.values()):
            raise ValueError("learned_k requires checkpoint/provenance paths and SHA-256 values")
        for name, value in values.items():
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"learned_selector.{name} must be a non-empty string or null")
        for name in ("checkpoint_sha256", "provenance_sha256"):
            value = values[name]
            if value is not None and not is_sha256(value):
                raise ValueError(f"learned_selector.{name} must be a 64-character SHA-256 hex digest")
        return self


@dataclass(frozen=True)
class SeedConfig:
    scenario_seeds: tuple[int, ...] = SCENARIO_SEEDS_DEFAULT
    selection_seed_base: int = 10_000
    v2x_seed_base: int = 20_000
    # Optional explicit overrides: mapping key "(scenario_seed, episode_index, strategy)" or
    # "scenario_seed:episode_index:strategy" is supported by helpers; direct maps may be used.
    explicit_selection_seeds: Mapping[str, int] = field(default_factory=dict)
    explicit_v2x_seeds: Mapping[str, int] = field(default_factory=dict)

    def validate(self) -> "SeedConfig":
        if not self.scenario_seeds:
            raise ValueError("seeds.scenario_seeds must be non-empty")
        seen = set()
        for s in self.scenario_seeds:
            _validate_non_negative_int("seeds.scenario_seeds[]", s)
            if s in seen:
                raise ValueError("seeds.scenario_seeds must not contain duplicates")
            seen.add(s)
        _validate_non_negative_int("seeds.selection_seed_base", self.selection_seed_base)
        _validate_non_negative_int("seeds.v2x_seed_base", self.v2x_seed_base)
        for name, mapping in (
            ("seeds.explicit_selection_seeds", self.explicit_selection_seeds),
            ("seeds.explicit_v2x_seeds", self.explicit_v2x_seeds),
        ):
            if mapping is None or not isinstance(mapping, Mapping):
                raise ValueError(f"{name} must be a mapping")
            for k, v in mapping.items():
                if not isinstance(k, str):
                    raise ValueError(f"{name} keys must be strings")
                _validate_non_negative_int(f"{name}[{k}]", v)
        return self


@dataclass(frozen=True)
class Milestone9Config:
    experiment_label: str = "milestone9_paired"
    strategies: tuple[str, ...] = STRATEGIES_DEFAULT
    episodes_per_seed: int = 1
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    v2x: V2XExperimentConfig = field(default_factory=V2XExperimentConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    learned_selector: LearnedSelectorConfig = field(default_factory=LearnedSelectorConfig)
    seeds: SeedConfig = field(default_factory=SeedConfig)
    host: str = "localhost"
    port: int = 2000
    # Reserved per-experiment TM range; 8000 is the shared CARLA default.
    tm_port: int = TM_EXPERIMENT_PORT_MIN
    carla_version: str = "0.9.16"
    # Frozen study protocol this run follows (see scripts.milestone9.protocol).
    # Required for every analysis run in a held-out town.
    frozen_protocol_path: Optional[str] = None
    frozen_protocol_sha256: Optional[str] = None

    def validate(self) -> "Milestone9Config":
        strategies = tuple(self.strategies)
        if len(strategies) < 2 or len(strategies) != len(set(strategies)):
            raise ValueError("strategies must contain at least two distinct strategies")
        if any(strategy not in SUPPORTED_STRATEGIES for strategy in strategies):
            raise ValueError(f"strategies must be drawn from {sorted(SUPPORTED_STRATEGIES)}")
        _validate_positive_int("episodes_per_seed", self.episodes_per_seed)
        self.environment.validate()
        if "fixed_radius_k" in strategies and float(self.environment.selection_radius_m) != 25.0:
            raise ValueError(
                "fixed_radius_k requires environment.selection_radius_m=25.0"
            )
        self.v2x.validate()
        self.controller.validate()
        self.learned_selector.validate(required="learned_k" in strategies)
        self.seeds.validate()
        if (self.frozen_protocol_path is None) != (self.frozen_protocol_sha256 is None):
            raise ValueError("frozen_protocol_path and frozen_protocol_sha256 must be set together")
        if self.frozen_protocol_sha256 is not None and not is_sha256(self.frozen_protocol_sha256):
            raise ValueError("frozen_protocol_sha256 must be a SHA-256 hex digest")
        _validate_positive_int("port", self.port)
        _validate_positive_int("tm_port", self.tm_port)
        if self.host.strip().lower() not in {"localhost", "127.0.0.1"}:
            raise ValueError(
                "TM ownership verification requires host localhost or 127.0.0.1"
            )
        if not TM_EXPERIMENT_PORT_MIN <= self.tm_port <= TM_EXPERIMENT_PORT_MAX:
            raise ValueError(
                f"tm_port must use the dedicated experiment range "
                f"[{TM_EXPERIMENT_PORT_MIN}, {TM_EXPERIMENT_PORT_MAX}]"
            )
        if self.environment.candidate_radius_m != self.v2x.communication_range_m:
            # Baseline protocol keeps candidate observation radius and comm range aligned.
            raise ValueError("candidate_radius_m and v2x.communication_range_m must match")
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable configuration dictionary."""
        d = asdict(self)
        # normalize tuples
        d["strategies"] = list(self.strategies)
        d["seeds"]["scenario_seeds"] = list(self.seeds.scenario_seeds)
        d["controller"]["parameters"] = dict(self.controller.parameters)
        d["seeds"]["explicit_selection_seeds"] = dict(self.seeds.explicit_selection_seeds)
        d["seeds"]["explicit_v2x_seeds"] = dict(self.seeds.explicit_v2x_seeds)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Milestone9Config":
        env_data = dict(data.get("environment", {}))
        env_data.setdefault("obs_profile", "baseline")
        env_data.setdefault("obs_dim", OBS_DIM_BASELINE)
        env = EnvironmentConfig(**env_data)
        v2x = V2XExperimentConfig(**dict(data.get("v2x", {})))
        ctrl_data = dict(data.get("controller", {}))
        controller = ControllerConfig(
            module=ctrl_data.get("module", CONTROLLER_MODULE),
            class_name=ctrl_data.get("class_name", ctrl_data.get("class", CONTROLLER_CLASS)),
            parameters=dict(ctrl_data.get("parameters", {})),
        )
        learned_data = dict(data.get("learned_selector", {}))
        learned_selector = LearnedSelectorConfig(
            checkpoint_path=learned_data.get("checkpoint_path"),
            checkpoint_sha256=learned_data.get("checkpoint_sha256"),
            provenance_path=learned_data.get("provenance_path"),
            provenance_sha256=learned_data.get("provenance_sha256"),
        )
        seed_data = dict(data.get("seeds", {}))
        seeds = SeedConfig(
            scenario_seeds=tuple(seed_data.get("scenario_seeds", SCENARIO_SEEDS_DEFAULT)),
            selection_seed_base=int(seed_data.get("selection_seed_base", 10_000)),
            v2x_seed_base=int(seed_data.get("v2x_seed_base", 20_000)),
            explicit_selection_seeds=dict(seed_data.get("explicit_selection_seeds", {})),
            explicit_v2x_seeds=dict(seed_data.get("explicit_v2x_seeds", {})),
        )
        cfg = cls(
            experiment_label=str(data.get("experiment_label", "milestone9_paired")),
            strategies=tuple(data.get("strategies", STRATEGIES_DEFAULT)),
            episodes_per_seed=int(data.get("episodes_per_seed", 1)),
            environment=env,
            v2x=v2x,
            controller=controller,
            learned_selector=learned_selector,
            seeds=seeds,
            host=str(data.get("host", "localhost")),
            port=int(data.get("port", 2000)),
            tm_port=int(data.get("tm_port", TM_EXPERIMENT_PORT_MIN)),
            carla_version=str(data.get("carla_version", "0.9.16")),
            frozen_protocol_path=data.get("frozen_protocol_path"),
            frozen_protocol_sha256=data.get("frozen_protocol_sha256"),
        )
        return cfg.validate()


def seed_key(scenario_seed: int, episode_index: int, strategy: str) -> str:
    return f"{int(scenario_seed)}:{int(episode_index)}:{strategy}"


def derive_selection_seed(cfg: Milestone9Config, scenario_seed: int, episode_index: int, strategy: str) -> int:
    """Return explicit, reproducible selection seed for an episode.

    Nearest-k selection is deterministic and does not consume RNG; a stable seed
    is still derived/logged for completeness. Random-k requires an explicit
    numpy.random.Generator seed: the runner must provide a fresh per-episode
    selector stream (see run_paired / seed-management strategy).
    """
    key = seed_key(scenario_seed, episode_index, strategy)
    if key in cfg.seeds.explicit_selection_seeds:
        return int(cfg.seeds.explicit_selection_seeds[key])
    return stable_seed(cfg.seeds.selection_seed_base, scenario_seed, episode_index, strategy, "selection")


def derive_v2x_seed(cfg: Milestone9Config, scenario_seed: int, episode_index: int, strategy: str) -> int:
    """Return the V2X channel seed, shared by every strategy in a pair.

    ``strategy`` is only used to look up an explicit override. If it changed the
    derived seed, arms of one pair would face different packet loss, and channel
    luck would be mixed into the strategy effect.
    """
    key = seed_key(scenario_seed, episode_index, strategy)
    if key in cfg.seeds.explicit_v2x_seeds:
        return int(cfg.seeds.explicit_v2x_seeds[key])
    return stable_seed(cfg.seeds.v2x_seed_base, scenario_seed, episode_index, "v2x")


def pair_id(experiment_id: str, scenario_seed: int, episode_index: int) -> str:
    return f"{experiment_id}__seed{int(scenario_seed)}__ep{int(episode_index)}"


def episode_id(experiment_id: str, scenario_seed: int, episode_index: int, strategy: str) -> str:
    return f"{pair_id(experiment_id, scenario_seed, episode_index)}__{strategy}"


def default_config() -> Milestone9Config:
    """Return the baseline Milestone 9 paired-experiment configuration."""
    return Milestone9Config().validate()


__all__ = [
    "CONTROLLER_CLASS",
    "CONTROLLER_MODULE",
    "ControllerConfig",
    "EnvironmentConfig",
    "LearnedSelectorConfig",
    "MARL_ALGORITHMS",
    "MARL_CONTROLLER_CLASS",
    "MARL_CONTROLLER_MODULE",
    "Milestone9Config",
    "SCENARIO_SEEDS_DEFAULT",
    "STRATEGIES_DEFAULT",
    "SUPPORTED_STRATEGIES",
    "SeedConfig",
    "V2XExperimentConfig",
    "default_config",
    "derive_selection_seed",
    "derive_v2x_seed",
    "episode_id",
    "is_sha256",
    "pair_id",
    "seed_key",
    "stable_seed",
]
