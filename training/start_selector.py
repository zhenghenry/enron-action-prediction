"""Prepare candidate contexts from one generator snapshot, including reserves for filtering."""

import json
from pathlib import Path
from training.joint import Worker, D, SELECTOR_TOP_P
from training.reward_version import HISTORY
from training.history_policy import valid, required_prompt


def prepare(tasks, worker, folder):
    results = {}
    busy = 0
    for i in range(0, len(tasks), 64):
        block = tasks[i : i + 64]
        response = worker.job(
            [
                dict(
                    id=t["id"],
                    messages=required_prompt(t["prompt"]) if HISTORY else t["prompt"],
                    count=len(t["candidates"]),
                    n=1,
                )
                for t in block
            ]
        )
        if HISTORY:
            for t in block:
                if not valid(response["result"][t["id"]][0], len(t["candidates"])):
                    raise ValueError("Invalid required history")
        results.update(response["result"])
        busy += response["seconds"]
        print("selector", len(results), flush=True)
    assert len(results) == len(tasks)
    (folder / "selections.json").write_text(
        json.dumps(
            dict(
                result=results,
                seconds=busy,
                top_p=SELECTOR_TOP_P,
                required_history=HISTORY,
            )
        )
    )
    worker.stop()


if __name__ == "__main__":
    import random

    tasks = json.loads(Path("data/dynamic-high/tasks.json").read_text())
    random.Random(1001).shuffle(tasks)
    folder = D / "step-01"
    folder.mkdir(exist_ok=False, parents=True)
    worker = Worker("generator", 1)
    worker.start()
    prepare(tasks, worker, folder)
