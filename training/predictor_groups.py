"""Distinguish the 32 predictions of one fixed context from generator draws."""

from collections import Counter
from statistics import mean
from dataclasses import dataclass

N = 32
BATCH = 64


@dataclass(frozen=True)
class Group:
    prompt_id: str
    context: tuple
    rewards: tuple

    def __post_init__(self):
        if len(self.rewards) != N or any(
            x not in (None, 0, 0.25, 0.75, 1) for x in self.rewards
        ):
            raise ValueError("Expected 32 graded or explicitly unscorable judgments")

    @property
    def valid(self):
        return tuple(x for x in self.rewards if x is not None)

    @property
    def status(self):
        if not self.valid:
            return "unscorable"
        if min(self.valid) == 1:
            return "all_correct"
        if not any(self.valid):
            return "all_wrong"
        if min(self.valid) == max(self.valid):
            return "constant_partial"
        return "retain"

    def advantages(self):
        if self.status != "retain":
            raise ValueError("Group was filtered")
        avg = mean(self.valid)
        return tuple(None if x is None else x - avg for x in self.rewards)


def summarize(groups):
    counts = Counter(g.status for g in groups)
    valid = [g for g in groups if g.status != "unscorable"]
    retained = [g for g in valid if g.status == "retain"]
    result = {
        f"sampling/{k}": counts[k]
        for k in (
            "retain",
            "all_wrong",
            "all_correct",
            "constant_partial",
            "unscorable",
        )
    }
    result["sampling/attempted"] = len(groups)
    result["sampling/zero_std"] = len(valid) - len(retained)
    result["sampling/partial_groups"] = sum(0 < len(g.valid) < N for g in groups)
    result["sampling/masked_draws"] = sum(N - len(g.valid) for g in groups)
    result["sampling/retained_draws"] = sum(len(g.valid) for g in retained)
    if valid:
        result["sampling/zero_std_fraction"] = 1 - len(retained) / len(valid)
        result["sampling/unfiltered_predictor_reward"] = mean(
            mean(g.valid) for g in valid
        )
    if retained:
        result["predictor/reward"] = mean(mean(g.valid) for g in retained)
    return result


def batch(groups):
    active = [g for g in groups if g.status == "retain"]
    if len(active) != BATCH or len({(g.prompt_id, g.context) for g in active}) != BATCH:
        raise ValueError("Expected 64 unique retained predictor prompts")
    return [(g.prompt_id, g.context, g.advantages()) for g in active]
