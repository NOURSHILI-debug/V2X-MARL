"""Frozen VDN, QMIX or MAPPO checkpoint used as the driving controller.

This lets the paired runner swap only the teammate selector while one trained
policy drives in every arm. It never learns and never explores. Each agent's
action depends only on that agent's own observation and mask, as in
decentralized execution. The centralized state is never used.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import hashlib
from pathlib import Path

import numpy as np

from marl.carla_adapter import CarlaMARLAdapter
from marl.checkpoints import ALGORITHMS, greedy_actions, load_learner_checkpoint


class MARLTeamController:
    """Choose deterministic joint actions with a hash-verified checkpoint."""

    def __init__(
        self,
        algorithm: str,
        checkpoint_path: str,
        checkpoint_sha256: str,
        training_seed: int,
        device: str = "cpu",
    ) -> None:
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}")
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"policy checkpoint not found: {path}. Checkpoints (*.pt) are not "
                "stored in git; copy the file from the machine that trained it."
            )
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual.lower() != str(checkpoint_sha256).lower():
            raise ValueError(
                f"policy checkpoint SHA-256 mismatch: expected {checkpoint_sha256}, got {actual}"
            )
        learner = load_learner_checkpoint(algorithm, path, device=device)
        # Read observed dims from the checkpoint's own metadata; do not assert
        # against hardcoded values. The adapter will use whatever dims the
        # environment supplies (56 for baseline, 60 for road profile).
        self.algorithm = algorithm
        self.training_seed = int(training_seed)
        self._learner = learner

    def act_team(
        self,
        agent_ids: Sequence[str],
        observations: Mapping[str, object],
        action_masks: Mapping[str, object],
        inactive_agents: Collection[str] = (),
    ) -> dict[str, int]:
        """Return one valid action per agent, in the environment's agent order.

        The order matters because the shared network identifies each agent by
        its position. Finished agents always receive KEEP.
        """
        adapter = CarlaMARLAdapter(agent_ids)
        n_agents_actual = len(adapter.agent_ids)
        if len(agent_ids) != n_agents_actual:
            raise ValueError(
                f"expected {n_agents_actual} agents (obs_dim={adapter.obs_dim}, "
                f"state_dim={adapter.state_dim}), got {len(agent_ids)}"
            )
        batch = adapter.pack(observations, action_masks, inactive_agents=inactive_agents)
        actions = greedy_actions(
            self.algorithm, self._learner, batch.observations, batch.action_masks
        )
        if not batch.action_masks[np.arange(n_agents_actual), actions].all():
            raise RuntimeError("the policy returned an action its mask does not allow")
        return adapter.action_dict(actions)


__all__ = ["MARLTeamController"]
