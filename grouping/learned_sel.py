"""Trainable, deterministic fixed-k teammate selector.

The selector scores eligible candidates from relative kinematics and returns the
top ``k`` via the shared ``Selection`` contract.  Callers provide the training
utilities because this repository has not established the research objective
that should generate them.  Evaluation before fitting is rejected so an
untrained model cannot be labelled a learned experimental condition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from envs.obs_builder import CANDIDATE_RANGE, V_MAX, to_ego_frame

from .base import Selection, _id_sort_key, _validate_pool

# Version 1 used world-frame offsets and no distance. Its choices depended on
# how the road happened to be oriented on the map, so it cannot be reused.
STATE_VERSION = 2
FEATURE_SCHEMA = "ego_frame_v2"
FEATURE_NAMES: tuple[str, ...] = (
    "forward_offset",
    "right_offset",
    "distance",
    "relative_forward_velocity",
    "relative_right_velocity",
    "sin_relative_heading",
    "cos_relative_heading",
)


class LearnedSelector:
    """A fitted, deterministic linear scorer over relative candidate features.

    Features (``FEATURE_NAMES``) are the candidate's position, distance, velocity
    and heading relative to the ego vehicle, all in the **ego frame**. They use
    only fields carried by V2X messages plus the ego vehicle's own state. Turning
    the whole scene on the map leaves them unchanged, which is required for a
    selector trained in one town to be meaningful in another.

    ``fit`` uses deterministic ridge regression against explicit scalar
    utilities. This creates the selector infrastructure without inventing a
    training signal or using evaluation data for fitting.
    """

    name = "learned_k"
    feature_dim = len(FEATURE_NAMES)

    def __init__(self, *, l2: float = 1e-6):
        l2 = float(l2)
        if not math.isfinite(l2) or l2 < 0.0:
            raise ValueError("l2 must be a finite non-negative number")
        self.l2 = l2
        self._weights = np.zeros(self.feature_dim, dtype=np.float64)
        self._bias = 0.0
        self._fitted = False

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def weights(self) -> np.ndarray:
        """Copy of learned feature weights for logging and provenance."""
        return self._weights.copy()

    @property
    def bias(self) -> float:
        return float(self._bias)

    @staticmethod
    def _ego_values(
        ego: Optional[Mapping[str, Any]],
    ) -> tuple[float, float, float, float, float, Any | None]:
        ego = {} if ego is None else ego
        try:
            values = tuple(
                float(ego.get(key, 0.0)) for key in ("x", "y", "vx", "vy", "yaw")
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("ego x/y/vx/vy/yaw must be numeric") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError("ego x/y/vx/vy/yaw must be finite")
        return (*values, ego.get("actor_id"))

    @classmethod
    def _features(
        cls, candidate: Mapping[str, Any], ego: Optional[Mapping[str, Any]]
    ) -> np.ndarray:
        ex, ey, evx, evy, eyaw, _ = cls._ego_values(ego)
        try:
            cx, cy = float(candidate["x"]), float(candidate["y"])
            cvx, cvy = float(candidate.get("vx", 0.0)), float(candidate.get("vy", 0.0))
            cyaw = float(candidate.get("yaw", eyaw))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("candidate features must be numeric") from exc
        if not all(math.isfinite(value) for value in (cx, cy, cvx, cvy, cyaw)):
            raise ValueError("candidate features must be finite")
        forward, right = to_ego_frame(cx, cy, ex, ey, eyaw)
        forward_velocity, right_velocity = to_ego_frame(
            cvx - evx, cvy - evy, 0.0, 0.0, eyaw
        )
        heading = cyaw - eyaw
        return np.asarray(
            (
                forward / CANDIDATE_RANGE,
                right / CANDIDATE_RANGE,
                math.hypot(cx - ex, cy - ey) / CANDIDATE_RANGE,
                forward_velocity / V_MAX,
                right_velocity / V_MAX,
                math.sin(heading),
                math.cos(heading),
            ),
            dtype=np.float64,
        )

    @classmethod
    def from_weights(cls, weights: Sequence[float], *, bias: float = 0.0) -> "LearnedSelector":
        """Build a ready-to-use selector from explicit feature weights."""
        return cls().load_state_dict(
            {
                "version": STATE_VERSION,
                "feature_schema": FEATURE_SCHEMA,
                "feature_dim": cls.feature_dim,
                "l2": 1e-6,
                "weights": weights,
                "bias": bias,
            }
        )

    def fit(
        self,
        pools: Sequence[Sequence[Mapping[str, Any]]],
        utilities: Sequence[Sequence[float]],
        *,
        egos: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
    ) -> "LearnedSelector":
        """Fit deterministic ridge scores to caller-provided training utilities.

        Each utility row aligns with its input pool. Invalid records and ego
        records are excluded identically during fitting and evaluation. The
        caller owns train/evaluation splitting and target construction.
        """
        if len(pools) != len(utilities):
            raise ValueError("pools and utilities must have the same length")
        if egos is None:
            egos = [None] * len(pools)
        if len(egos) != len(pools):
            raise ValueError("egos and pools must have the same length")

        rows: list[np.ndarray] = []
        targets: list[float] = []
        for pool, utility_row, ego in zip(pools, utilities, egos):
            if len(pool) != len(utility_row):
                raise ValueError("each utility row must match its candidate pool")
            ego_actor_id = ego.get("actor_id") if ego is not None else None
            eligible = {
                index
                for index, *_ in _validate_pool(pool, ego_actor_id=ego_actor_id)
            }
            for index, (candidate, utility) in enumerate(zip(pool, utility_row)):
                if index not in eligible:
                    continue
                target = float(utility)
                if not math.isfinite(target):
                    raise ValueError("training utilities must be finite")
                rows.append(self._features(candidate, ego))
                targets.append(target)
        if not rows:
            raise ValueError("at least one eligible candidate is required to fit")

        x = np.vstack(rows)
        y = np.asarray(targets, dtype=np.float64)
        design = np.column_stack((x, np.ones(len(x), dtype=np.float64)))
        penalty = np.eye(self.feature_dim + 1, dtype=np.float64) * self.l2
        penalty[-1, -1] = 0.0
        params = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        self._weights = params[:-1]
        self._bias = float(params[-1])
        self._fitted = True
        return self

    def state_dict(self) -> dict[str, Any]:
        """Return fitted parameters for checkpointing and provenance."""
        if not self._fitted:
            raise RuntimeError("cannot export an unfitted learned selector")
        return {
            "version": STATE_VERSION,
            "feature_schema": FEATURE_SCHEMA,
            "feature_dim": self.feature_dim,
            "l2": self.l2,
            "weights": self._weights.copy(),
            "bias": self._bias,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> "LearnedSelector":
        """Load a validated fitted checkpoint state."""
        if (
            int(state.get("version", 0)) != STATE_VERSION
            or str(state.get("feature_schema")) != FEATURE_SCHEMA
            or int(state.get("feature_dim", 0)) != self.feature_dim
        ):
            raise ValueError(
                "unsupported learned selector state: expected feature schema "
                f"{FEATURE_SCHEMA!r} (version {STATE_VERSION}). Older selectors "
                "used world-frame features and must be retrained."
            )
        weights = np.asarray(state.get("weights"), dtype=np.float64)
        bias = float(state.get("bias"))
        if (
            weights.shape != (self.feature_dim,)
            or not np.all(np.isfinite(weights))
            or not math.isfinite(bias)
        ):
            raise ValueError("learned selector state contains invalid parameters")
        self._weights = weights.copy()
        self._bias = bias
        self._fitted = True
        return self

    def save(self, path: str | Path) -> None:
        """Write a compact NumPy checkpoint containing fitted parameters."""
        np.savez(Path(path), **self.state_dict())

    @classmethod
    def load(cls, path: str | Path) -> "LearnedSelector":
        """Load a selector checkpoint written by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as checkpoint:
            state = {key: checkpoint[key] for key in checkpoint.files}
        return cls(l2=float(np.asarray(state["l2"]))).load_state_dict(state)

    def select(
        self,
        pool: Sequence[Mapping[str, Any]],
        k: int = 2,
        *,
        ego: Optional[Mapping[str, Any]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Selection:
        """Return top-scoring eligible records in deterministic score/ID order."""
        del rng
        if not self._fitted:
            raise RuntimeError(
                "learned_k requires fitted weights; call fit() or load_state_dict() first"
            )
        k = int(k)
        if k < 1:
            raise ValueError("k must be >= 1")
        _, _, _, _, _, ego_actor_id = self._ego_values(ego)
        validated = _validate_pool(pool, ego_actor_id=ego_actor_id)
        scored = [
            (
                float(self._features(candidate, ego) @ self._weights + self._bias),
                _id_sort_key(actor_id),
                index,
                actor_id,
                candidate,
            )
            for index, actor_id, _x, _y, candidate in validated
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored[: min(k, len(scored))]
        take = len(chosen)
        return Selection(
            strategy=self.name,
            k=k,
            indices=tuple(item[2] for item in chosen) + (-1,) * (k - take),
            ids=tuple(item[3] for item in chosen) + (None,) * (k - take),
            records=tuple(item[4] for item in chosen) + (None,) * (k - take),
            scores=tuple(item[0] for item in chosen) + (None,) * (k - take),
            pool_size=len(validated),
            candidate_ids=tuple(item[1] for item in validated),
        )
