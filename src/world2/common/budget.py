"""Wall-clock budgets so Kaggle stages stop before the session limit and resume later."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class TimeBudget:
    """``should_stop()`` turns true ``margin_s`` before ``deadline`` (absolute ``time.time()``)."""

    deadline: float | None = None
    margin_s: float = 0.0
    started: float = field(default_factory=time.time)

    @classmethod
    def from_timeout(cls, timeout_s: float | None, margin_s: float = 20 * 60) -> TimeBudget:
        if timeout_s is None:
            return cls(None, 0.0)
        now = time.time()
        # keep at least 10% of the timeout as working time even for short budgets
        margin = min(margin_s, 0.9 * timeout_s)
        return cls(now + timeout_s, margin, now)

    @classmethod
    def unlimited(cls) -> TimeBudget:
        return cls(None, 0.0)

    def elapsed(self) -> float:
        return time.time() - self.started

    def remaining(self) -> float:
        if self.deadline is None:
            return float("inf")
        return self.deadline - self.margin_s - time.time()

    def should_stop(self) -> bool:
        return self.remaining() <= 0.0
