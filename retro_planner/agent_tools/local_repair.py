"""Failure-triggered dynamic Top-k policy for ChemEnzy MCTS* repair."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class LocalRepairDecision:
    """One auditable candidate-widening decision."""

    current_top_k: int
    next_top_k: int
    parent_rank: int
    parent_top_k: int
    normalized_rank: float
    repair_attempt: int
    capped: bool

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["normalized_rank"] = round(self.normalized_rank, 6)
        return value


@dataclass(frozen=True)
class DynamicTopKPolicy:
    """Convert a parent-candidate rank into a bounded repair width.

    Formula::

        q = (rank - 1) / (parent_top_k - 1)
        K_next = min(K_max, max(K_current + delta,
                     ceil(K0 * (1 + rank_scale*q) * growth**attempt)))

    A low-ranked incoming choice therefore receives more alternatives at the
    next failed OR node. Root repair deliberately uses q=1 because it has no
    incoming candidate rank.
    """

    base_top_k: int = 10
    max_top_k: int = 50
    rank_scale: float = 1.0
    retry_growth: float = 1.5
    min_increment: int = 2

    def __post_init__(self) -> None:
        if self.base_top_k < 1:
            raise ValueError("base_top_k must be at least 1")
        if self.max_top_k < self.base_top_k:
            raise ValueError("max_top_k must be >= base_top_k")
        if self.rank_scale < 0:
            raise ValueError("rank_scale must be non-negative")
        if self.retry_growth < 1:
            raise ValueError("retry_growth must be at least 1")
        if self.min_increment < 1:
            raise ValueError("min_increment must be at least 1")

    @staticmethod
    def normalized_parent_rank(rank: int, parent_top_k: int) -> float:
        width = max(1, int(parent_top_k))
        bounded_rank = max(1, min(int(rank), width))
        if width == 1:
            return 0.0
        return (bounded_rank - 1) / (width - 1)

    def decide(
        self,
        *,
        current_top_k: int,
        parent_rank: Optional[int],
        parent_top_k: Optional[int],
        repair_attempt: int = 0,
        root: bool = False,
    ) -> LocalRepairDecision:
        current = max(self.base_top_k, int(current_top_k))
        parent_width = max(1, int(parent_top_k or self.base_top_k))
        rank = parent_width if root or parent_rank is None else int(parent_rank)
        rank = max(1, min(rank, parent_width))
        q = self.normalized_parent_rank(rank, parent_width)
        raw = math.ceil(
            self.base_top_k
            * (1.0 + self.rank_scale * q)
            * (self.retry_growth ** max(0, int(repair_attempt)))
        )
        uncapped = max(current + self.min_increment, raw)
        next_top_k = min(self.max_top_k, uncapped)
        return LocalRepairDecision(
            current_top_k=current,
            next_top_k=next_top_k,
            parent_rank=rank,
            parent_top_k=parent_width,
            normalized_rank=q,
            repair_attempt=max(0, int(repair_attempt)),
            capped=next_top_k < uncapped or next_top_k == self.max_top_k,
        )


__all__ = ["DynamicTopKPolicy", "LocalRepairDecision"]
