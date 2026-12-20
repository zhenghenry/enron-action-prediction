"""Dispatch one predictor input per selected context, keeping targets off the generation path."""

from training.paired import request
from training.reward_version import V4, HISTORY
from training.history_policy import valid


def inputs(task, draw, index):
    if HISTORY and not valid(draw, len(task["candidates"])):
        raise ValueError("History required")
    if (
        len(set(draw)) != len(draw)
        or len(draw) > 3
        or any(type(i) != int or not 0 <= i < len(task["candidates"]) for i in draw)
    ):
        raise ValueError("invalid selection")
    sel = tuple(sorted(draw))
    return dict(
        index=index,
        id=task["id"],
        messages=request(task, sel),
        selected=bool(sel),
        controls=32 if V4 and not HISTORY and sel else 0,
        base=request(task, ()),
        target=task["target"],
    )
