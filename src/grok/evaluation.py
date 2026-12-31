"""Trusted time and hit rules. Keep this module outside candidate execution."""
import math
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns


@dataclass(frozen=True)
class Outcome:
    status: str
    seconds: float
    capped: float
    reward: float


def outcome(status, seconds, budget):
    """Preserve both measured and capped times, including invalid attempts."""
    if not (math.isfinite(budget) and budget > 0 and math.isfinite(seconds) and seconds >= 0):
        raise ValueError("Invalid clock")
    if status == "hit" and seconds >= budget:
        status = "timeout"
    cost = seconds if status == "hit" else budget
    return Outcome(status, seconds, cost, 1 - cost/budget)


class Clock:
    """Only enter after a worker barrier. Leave after its final CUDA synchronization."""
    def __init__(self, ns=0, tick=perf_counter_ns):
        self.ns, self.tick, self.active = ns, tick, False

    @property
    def seconds(self):
        return self.ns / 1e9

    @contextmanager
    def training(self):
        """Use a monotonic wall clock. https://docs.python.org/3/library/time.html"""
        if self.active:
            raise RuntimeError("Nested timing")
        self.active = True
        start = self.tick()
        try:
            yield
        finally:
            self.ns += self.tick() - start
            self.active = False


class Gate:
    """Full-batch pilot. One update processes one pass over the training split."""
    def __init__(self, target, budget, interval=25):
        if target not in ("generalization", "grokking", "stable") or interval < 1:
            raise ValueError("Bad gate")
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("Bad budget")
        self.target, self.budget, self.interval = target, budget, interval
        self.next_update = self.streak = self.last = 0
        self.gap = self.done = False

    def check(self, update, train, validation, seconds):
        """Apply integer cutoffs to both counts from one immutable snapshot."""
        if (self.done or update != self.next_update or not math.isfinite(seconds)
                or seconds < self.last or (update == 0 and seconds != 0)
                or type(train) is not int or type(validation) is not int
                or not 0 <= train <= 3830 or not 0 <= validation <= 8939):
            raise ValueError("Invalid, missing or repeated observation")
        self.next_update += self.interval
        self.last = seconds
        self.gap |= train * 100 >= 99 * 3830 and validation * 10 <= 8939
        self.streak = self.streak + 1 if validation * 100 >= 99 * 8939 else 0
        if seconds >= self.budget:
            reason = "timeout"
        elif self.streak < (3 if self.target == "stable" else 1):
            return None
        elif self.target == "grokking" and not self.gap:
            reason = "no_gap"
        else:
            reason = "hit"
        self.done = True
        return outcome(reason, seconds, self.budget)


def paired(frozen, trained, budget):
    """Scenario-level paired percentile bootstrap. See scipy.stats.bootstrap."""
    import numpy as np
    from scipy.stats import bootstrap
    x, y = (np.asarray(a, dtype=float) for a in (frozen, trained))
    if (x.ndim != 1 or x.shape != y.shape or x.size < 2 or not 0 < budget < math.inf
            or not all(((a >= 0) & (a <= budget)).all() for a in (x, y))):
        raise ValueError("Require complete pairs of capped seconds")
    d = x - y
    ci = None
    if np.ptp(d):
        stat = bootstrap((d,), np.mean, method="percentile", n_resamples=10_000,
                         rng=np.random.default_rng(943), confidence_level=0.95)
        ci = list(map(float, stat.confidence_interval))
    return dict(pairs=len(d), saved=float(d.mean()), interval=ci, differences=d.tolist())
