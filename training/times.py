"""Wall time with overlapping intervals counted once per role."""

from collections import defaultdict
from contextlib import contextmanager
from time import monotonic

spans = defaultdict(list)


@contextmanager
def measure(role):
    start = monotonic()
    try:
        yield
    finally:
        spans[role].append((start, monotonic()))


def occupied(intervals):
    duration = 0
    end = float("-inf")
    for a, b in sorted(intervals):
        assert a <= b
        duration += max(0, b - max(end, a))
        end = max(end, b)
    return duration


def summary(start, training, rollout):
    wall = monotonic() - start
    predictor = occupied(spans["predictor"])
    out = {
        "timing/step_s": wall,
        "timing/trainer_active_s": training,
        "timing/trainer_idle_s": wall - training,
        "timing/generator_step_s": rollout,
        "timing/rollout_idle_s": wall - rollout,
        "timing/predictor_step_s": predictor,
        "timing/predictor_idle_s": wall - predictor,
        "timing/judge_step_s": occupied(spans["judge"]),
        "timing/prefill_step_s": occupied(spans["prefill"]),
        "train/predictor_calls": len(spans["predictor"]),
    }
    return out
