"""Load saved VDN, QMIX and MAPPO learners (no CARLA dependency).

Shared by the trainer, which re-checks every checkpoint it writes, and by the
frozen-policy controller, so both load checkpoints in exactly the same way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

ALGORITHMS = ("vdn", "qmix", "mappo")


def load_learner_checkpoint(algorithm: str, path: str | Path, device: str = "cpu") -> Any:
    """Return the learner stored at ``path``.

    Building the networks draws from PyTorch's global random generator. The
    generator is restored afterwards, so loading a checkpoint (for example for
    a mid-training validation) cannot change the training run around it.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unsupported algorithm {algorithm!r}")
    with torch.random.fork_rng(devices=[]):
        if algorithm == "vdn":
            from marl.vdn import VDN

            return VDN.from_checkpoint(path, device=device)
        if algorithm == "qmix":
            from marl.qmix import QMIX

            return QMIX.from_checkpoint(path, device=device)
        from marl.mappo import MAPPO

        return MAPPO.from_checkpoint(path, device=device)


def greedy_actions(algorithm: str, learner: Any, observations: Any, action_masks: Any) -> Any:
    """Return deterministic evaluation actions from local observations only."""
    if algorithm == "mappo":
        return learner.act(observations, action_masks, deterministic=True)
    return learner.act(observations, action_masks, epsilon=0.0)


__all__ = ["ALGORITHMS", "greedy_actions", "load_learner_checkpoint"]
