"""Candidate selection module (teammate-selection research).

Provides CARLA-, Gymnasium-, PyTorch- and V2X-channel-independent selectors
that choose ``k`` teammates from an eligible candidate pool, without modifying
the 56-dimensional observation contract.

Public API:
    Selection          -- immutable selection result
    NearestSelector    -- nearest-k selection (strategy "nearest_k")
    RandomSelector     -- random-k selection without replacement (strategy "random_k")
    LearnedSelector    -- fitted deterministic learned scorer (strategy "learned_k")
    make_selector      -- factory returning a selector for a configured mode
"""

from __future__ import annotations

from typing import Optional

from .base import Selection
from .learned_sel import LearnedSelector
from .random_sel import RandomSelector
from .radius import FixedRadiusSelector, NearestSelector

_SELECTORS: dict[str, object] = {
    "nearest_k": NearestSelector,
    "random_k": RandomSelector,
    "learned_k": LearnedSelector,
    "fixed_radius_k": FixedRadiusSelector,
}

# Modes that mean "no selection; keep the legacy full-pool behaviour."
_LEGACY_MODES = frozenset({None, "legacy", "disabled", "none", "off"})


def make_selector(
    mode: Optional[str],
    *,
    learned_selector: Optional[LearnedSelector] = None,
    radius_m: float = 25.0,
) -> Optional[NearestSelector | FixedRadiusSelector | RandomSelector | LearnedSelector]:
    """Return a selector instance for the configured selection ``mode``.

    Args:
        mode: One of ``"nearest_k"``, ``"fixed_radius_k"``, ``"random_k"``, ``"learned_k"``, or a
            legacy/disabled mode (``None``, ``"legacy"``, ``"disabled"``,
            ``"none"``, ``"off"``) which returns ``None`` meaning "no selection".

    Returns:
        A selector instance, or ``None`` for legacy/disabled modes.

    Raises:
        ValueError: if ``mode`` is not recognised. No silent fallback is
            performed.
    """
    if mode in _LEGACY_MODES:
        return None
    key = str(mode).strip().lower()
    if key in _LEGACY_MODES:
        return None
    if key not in _SELECTORS:
        raise ValueError(
            f"unknown selection mode {mode!r}; expected one of "
            "'nearest_k', 'fixed_radius_k', 'random_k', 'learned_k', or a legacy/disabled mode"
        )
    if key == "learned_k":
        if learned_selector is None or not learned_selector.fitted:
            raise ValueError("learned_k requires an explicitly loaded fitted selector")
        return learned_selector
    if key == "fixed_radius_k":
        if learned_selector is not None:
            raise ValueError("learned_selector may only be supplied for learned_k")
        return FixedRadiusSelector(radius_m=radius_m)
    if learned_selector is not None:
        raise ValueError("learned_selector may only be supplied for learned_k")
    return _SELECTORS[key]()


__all__ = [
    "LearnedSelector",
    "FixedRadiusSelector",
    "NearestSelector",
    "RandomSelector",
    "Selection",
    "make_selector",
]
