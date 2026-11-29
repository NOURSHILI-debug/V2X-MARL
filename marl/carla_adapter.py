"""CARLA-to-existing-MARL interface helpers (no CARLA dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CarlaStepBatch:
    observations: np.ndarray
    state: np.ndarray
    action_masks: np.ndarray


class CarlaMARLAdapter:
    """Pack the current CARLA env's dict API into existing learner contracts.

    Central state is the ordered concatenation of the four agents' 56-D local
    observations (224 floats). This is a deterministic CTDE state without new
    privileged sensors or environment/reward changes. Execution actors still
    receive only their own observation and mask through the learner APIs.
    """

    def __init__(self, agent_ids: Sequence[str], obs_dim: int = 56, n_actions: int = 6):
        self.agent_ids = tuple(agent_ids)
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        if not self.agent_ids or self.obs_dim != 56 or self.n_actions != 6:
            raise ValueError("CARLA adapter requires agents and the fixed 56-D/6-action contract")
        if len(set(self.agent_ids)) != len(self.agent_ids):
            raise ValueError("agent_ids must be unique")
        self.state_dim = len(self.agent_ids) * self.obs_dim

    def pack(self, observations: Mapping[str, object], action_masks: Mapping[str, object]) -> CarlaStepBatch:
        missing_obs = [agent for agent in self.agent_ids if agent not in observations]
        missing_masks = [agent for agent in self.agent_ids if agent not in action_masks]
        if missing_obs or missing_masks:
            raise ValueError(f"missing agents: observations={missing_obs}, masks={missing_masks}")
        obs = np.stack([np.asarray(observations[a], dtype=np.float32) for a in self.agent_ids])
        masks = np.stack([np.asarray(action_masks[a], dtype=bool) for a in self.agent_ids])
        if obs.shape != (len(self.agent_ids), self.obs_dim):
            raise ValueError(f"observations must have shape {(len(self.agent_ids), self.obs_dim)}")
        if masks.shape != (len(self.agent_ids), self.n_actions):
            raise ValueError(f"action masks must have shape {(len(self.agent_ids), self.n_actions)}")
        if not np.isfinite(obs).all() or np.any(~masks.any(axis=1)):
            raise ValueError("observations must be finite and every agent needs a valid action")
        return CarlaStepBatch(obs, obs.reshape(-1).copy(), masks)

    def action_dict(self, actions: Sequence[int]) -> dict[str, int]:
        values = np.asarray(actions)
        if values.shape != (len(self.agent_ids),) or np.any(values < 0) or np.any(values >= self.n_actions):
            raise ValueError("actions must contain one valid action per configured agent")
        return {agent: int(values[i]) for i, agent in enumerate(self.agent_ids)}

    @staticmethod
    def team_reward(info: Mapping[str, object]) -> float:
        value = info.get("team_reward")
        if value is None or not np.isfinite(float(value)):
            raise ValueError("CARLA step info must contain finite existing team_reward")
        return float(value)

    def episode_flags(self, terminated: Mapping[str, bool], truncated: Mapping[str, bool]) -> tuple[bool, bool]:
        # Environment has shared episode termination; require all configured keys.
        if any(agent not in terminated or agent not in truncated for agent in self.agent_ids):
            raise ValueError("termination dictionaries must cover every configured agent")
        # A single agent's goal flag is an individual lifecycle event. The
        # environment ends the team episode only when all agents are done (or
        # shared truncation marks all agents).
        return all(bool(terminated[a]) for a in self.agent_ids), all(bool(truncated[a]) for a in self.agent_ids)


__all__ = ["CarlaMARLAdapter", "CarlaStepBatch"]
