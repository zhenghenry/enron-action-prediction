"""Replay full V4 explanations separately and flag score changes without rewriting original grades."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from signal_pilot import judge
from training.reward_version import RUBRIC, score
from training.status_rule import instructions


def explain(folder):
    dest = folder / "explanation-replays.jsonl"
    if dest.exists():
        return
    items = {
        x["case"]: x
        for p in folder.glob("*-blind.jsonl")
        for x in map(json.loads, p.open())
    }
    scores = {
        x["case"]: x["reward"]
        for p in folder.glob("*-verdicts.jsonl")
        for x in map(json.loads, p.open())
    }

    def run(k):
        x = items[k]
        try:
            v, _ = judge(
                x["request"],
                x["reply"],
                x["prediction"],
                rubric=instructions(RUBRIC, x["prediction"]),
            )
            y = score(v)
        except ValueError:
            v = y = None
        return dict(
            case=k,
            original=scores[k],
            replay=y,
            agrees=y == scores[k],
            replayed_verdict=v,
        )

    with ThreadPoolExecutor(16) as pool:
        rows = list(
            pool.map(
                run,
                [
                    k
                    for k, v in items.items()
                    if v["prediction"] and scores[k] is not None
                ],
            )
        )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
    tmp.replace(dest)
