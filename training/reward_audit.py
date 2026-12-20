"""Reproducible blind review and paired frozen judge replay on a viewer snapshot."""

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from signal_pilot import judge

D = Path("data/paired/audit")
D.mkdir(exist_ok=True)
sample = D / "sample.json"
results = D / "replay.jsonl"


def select():
    if sample.exists():
        return json.loads(sample.read_text())
    data = json.JSONDecoder().raw_decode(
        (D.parent / "generations.html").read_text().split("const {cases,system}=")[1]
    )[0]["cases"]
    rng = random.Random(78294)
    rows = []
    for status, count, size in [
        ("retain", 50, 4),
        ("all_wrong", 10, 2),
        ("all_correct", 1, 2),
    ]:
        pool = [
            a
            for a in data
            if a["status"] == status
            and not a["featured"]
            and a["code"] not in ("6-e25c1a44", "6-cd650880")
        ]
        for a in rng.sample(pool, min(count, len(pool))):
            by = [
                [i for i, d in enumerate(a["draws"]) if d["original"] == y]
                for y in (0, 1)
            ]
            n = max(min(2, len(by[1])), size - len(by[0]))
            ix = rng.sample(by[0], size - n) + rng.sample(by[1], n)
            rng.shuffle(ix)
            draws = []
            for i in ix:
                d = a["draws"][i]
                y = d["original"]
                draws.append(
                    {
                        "draw": i + 1,
                        "actions": d["actions"],
                        "original": y,
                        "weight": len(pool)
                        / min(count, len(pool))
                        * len(by[y])
                        / (n if y else size - n),
                    }
                )
            rows.append(
                {
                    "code": a["code"],
                    "status": status,
                    "ctx": a["ctx"],
                    "reply": a["reply"],
                    "draws": draws,
                }
            )
    rng.shuffle(rows)
    sample.write_text(json.dumps(rows))
    return rows


def replay(version=None):
    rubric = Path(f"training/judge_{version}.txt").read_text() if version else None
    output = D / f"replay-{version}.jsonl" if rubric else results
    done = (
        {json.loads(x)["key"] for x in output.read_text().splitlines()}
        if output.exists()
        else set()
    )

    def run(a, d):
        if not d["actions"]:
            return {"scorable": True, "decision": "wrong", "details": "inapplicable"}
        try:
            return judge(a["ctx"], a["reply"], d["actions"], rubric=rubric)[0]
        except ValueError:
            return {"scorable": False}

    with ThreadPoolExecutor(18) as pool, output.open("a") as f:
        jobs = {
            pool.submit(run, a, d): f"{i}.{j}"
            for i, a in enumerate(select())
            for j, d in enumerate(a["draws"])
            if f"{i}.{j}" not in done
        }
        for job in as_completed(jobs):
            print(
                json.dumps({"key": jobs[job], "verdict": job.result()}),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    import sys

    replay("v3" if "--v3" in sys.argv else "v2" if "--v2" in sys.argv else None)
