"""Offline Twiss candidate review. Inputs contain no independent tracking verdicts."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Candidate:
    setting: tuple[float, ...]
    score: float
    eligible: bool = True

    def __post_init__(self):
        if not isinstance(self.setting, tuple) or not self.setting or not all(map(math.isfinite, self.setting)):
            raise ValueError("Invalid candidate setting")
        if not math.isfinite(self.score) or self.score < 1. or type(self.eligible) is not bool:
            raise ValueError("Invalid observed mismatch or model flag")


@dataclass(frozen=True)
class Confirmation:
    """Worst-plane Bmag from the mean log widths and from each of two fresh scans."""
    pooled: float
    first: float
    second: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 1. for v in (self.pooled, self.first, self.second)):
            raise ValueError("Invalid remeasurement")


@dataclass(frozen=True)
class Decision:
    selected: int | None
    evaluations: int
    reviewed: tuple[int, ...]
    reason: str

    @property
    def scans(self):
        return self.evaluations + 2*len(self.reviewed)


def review(observations, remeasure, *, budget, limit, early_after=None, require_both=True):
    """Consume a lazy search history starting with the baseline at index zero.

    The budget counts complete scans, including the baseline and two fresh
    scans per review. An early rejection retires that setting and allows
    one final review if affordable. Remeasurements never train the optimizer.
    """
    if type(budget) is not int or budget < 4 or not math.isfinite(limit) or limit <= 1:
        raise ValueError("Invalid scan budget or mismatch limit")
    if early_after is not None and (type(early_after) is not int or early_after < 2):
        raise ValueError("Invalid first review point")
    if type(require_both) is not bool:
        raise ValueError("Invalid confirmation mode")
    stream = iter(observations)
    history, reviewed, excluded = [], [], set()
    while budget-len(history)-2*len(reviewed) >= 2:
        end = budget-2*(len(reviewed)+1)
        while len(history) < end:
            observation = next(stream, None)
            if not isinstance(observation, Candidate):
                raise ValueError("Incomplete search observations")
            if not history:
                excluded.add(observation.setting)
            elif len(observation.setting) != len(history[0].setting):
                raise ValueError("Candidate dimension changed")
            history.append(observation)
            if early_after is not None and not reviewed and len(history) >= early_after:
                if any(r.eligible and r.score <= limit and r.setting not in excluded for r in history):
                    break
        candidates = (i for i, r in enumerate(history)
                      if r.eligible and r.score <= limit and r.setting not in excluded)
        best = min(candidates, key=lambda i: history[i].score, default=None)
        if best is None:
            break
        result = remeasure(best)
        if not isinstance(result, Confirmation):
            raise ValueError("Incomplete confirmation")
        reviewed.append(best)
        score = max(result.first, result.second) if require_both else result.pooled
        if score <= limit:
            return Decision(best, len(history), tuple(reviewed), "confirmed")
        excluded.add(history[best].setting)
    return Decision(None, len(history), tuple(reviewed), "not_confirmed" if reviewed else "no_candidate")
