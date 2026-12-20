"""Re-score a fixed review set. Never write to the training ledger."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from signal_pilot import judge
from training.paired import request

D = Path("data/paired")
FEATURED = [
    (4, "1d38cece"),
    (4, "d9eeb7a9"),
    (4, "ed6c2429"),
    (3, "3d3800b9"),
    (4, "1cbc9adc"),
    (4, "e3673a8d"),
]


def replay():
    tasks = {t["id"]: t for t in json.load(open("data/dynamic-high/tasks.json"))}
    path = D / "judge-replays.jsonl"
    done = {json.loads(x)["key"] for x in path.open()} if path.exists() else set()

    def one(k, t, r, o):
        context = json.loads(request(t, r["context"])[1]["content"])
        if not o["actions"] or o["truncated"]:
            return dict(key=k, skipped=True)
        try:
            j, _ = judge(context, t["reply"], o["actions"])
            score = (
                int(j["decision"] == "match" and j["details"] != "contradicted")
                if j["scorable"]
                else None
            )
            return dict(key=k, verdict=j, score=score)
        except ValueError:
            return dict(key=k, invalid=True)

    with ThreadPoolExecutor(16) as pool, path.open("a") as out:
        pending = []
        for n, prefix in FEATURED:
            folder = D / f"step-{n:02d}"
            r = next(
                x
                for x in map(json.loads, (folder / "rows.jsonl").open())
                if x["id"].startswith(prefix)
            )
            t = tasks[r["id"]]
            draws = json.load((folder / "actions.json").open())[t["id"]]
            for i, o in enumerate(draws):
                k = f"{n}-{t['id']}-{i}"
                if k not in done:
                    pending.append(pool.submit(one, k, t, r, o))
        for f in as_completed(pending):
            print(json.dumps(f.result()), file=out, flush=True)


if __name__ == "__main__":
    replay()
