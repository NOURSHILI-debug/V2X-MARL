"""Group-size control: compare *who* is selected at an equal group size.

``fixed_radius_k`` only accepts teammates inside its radius, so it often selects
fewer than ``k``. The other strategies draw from the whole eligible pool and
usually fill more slots. A difference in driving performance could then come
from group size rather than from the choice of teammates.

:class:`SizeMatchedSelector` removes that difference at each decision. It counts
how many teammates the fixed-radius rule would select from the *same* pool, and
lets the wrapped strategy select exactly that many. It only lowers the cap: it
never adds a candidate, and fixed-radius selection itself is unchanged.

Sizes are equal for the same pool. After the first action, each strategy follows
its own trajectory and can meet different pools, so realized sizes must still be
checked in the analysis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Optional

import numpy as np

from .base import Selection
from .radius import FixedRadiusSelector

NATURAL = "natural"
MATCHED_FIXED_RADIUS = "matched_fixed_radius"
GROUP_SIZE_CONTROLS: tuple[str, ...] = (NATURAL, MATCHED_FIXED_RADIUS)


class SizeMatchedSelector:
    """Limit ``inner`` to the group size the fixed-radius rule would realize."""

    def __init__(self, inner: Any, reference: FixedRadiusSelector):
        self.inner = inner
        self.reference = reference

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def radius_m(self) -> float:
        return self.reference.radius_m

    def select(
        self,
        pool: Sequence[Mapping[str, Any]],
        k: int = 2,
        *,
        ego: Optional[Mapping[str, Any]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Selection:
        k = int(k)
        reference = self.reference.select(pool, k=k, ego=ego)
        cap = reference.selected_count
        if cap == 0:
            # The reference selected nobody, so its result is already a fully
            # padded selection over the same pool. Scores are all None.
            return replace(reference, strategy=self.name, size_cap=0)
        chosen = self.inner.select(pool, k=cap, ego=ego, rng=rng)
        padding = k - cap
        return replace(
            chosen,
            k=k,
            indices=chosen.indices + (-1,) * padding,
            ids=chosen.ids + (None,) * padding,
            records=chosen.records + (None,) * padding,
            scores=chosen.scores + (None,) * padding,
            size_cap=cap,
        )


__all__ = [
    "GROUP_SIZE_CONTROLS",
    "MATCHED_FIXED_RADIUS",
    "NATURAL",
    "SizeMatchedSelector",
]
