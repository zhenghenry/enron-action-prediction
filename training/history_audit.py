"""Measure retrieval by request, menu overlap and observed teacher reward."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def subject(s):
    return re.sub(r"^(?:(?:re|fw|fwd)\s*:\s*)+", "", s.lower().strip()).strip()


def main():
    root = Path("data/paired")
    tasks = {
        t["id"]: t for t in json.loads(Path("data/dynamic-high/tasks.json").read_text())
    }
    summary = defaultdict(list)
    by_id = Counter()
    scores = defaultdict(list)
    for step in range(1, 8):
        folder = root / f"step-{step:02}"
        draws = json.loads((folder / "selections.json").read_text())["result"]
        print(step, len(draws), sum(not d[0] for d in draws.values()))
        for k, (sel,) in draws.items():
            t = tasks[k]
            req = json.loads(t["prompt"][1]["content"])
            r = req["request"]
            same = bool(subject(r["subject"])) and any(
                subject(m["subject"]) == subject(r["subject"])
                for m in req["candidates"]
            )
            contact = any(m["sender"] == r["sender"] for m in req["candidates"])
            by_id[k] += not sel
            for key in [
                t["category"],
                ("subject", same),
                ("sender", contact),
                ("strong", t["strong"]),
                "total",
            ]:
                summary[key].append(int(not sel))
        for r in map(json.loads, (folder / "rows.jsonl").open()):
            if "teacher" in r:
                assert sorted(draws[r["id"]][0]) == sorted(r["context"])
                scores[bool(r["context"])].append(r)
    print("empty counts per task", Counter(by_id.values()))
    for k, v in summary.items():
        print(k, len(v), round(mean(v), 4))
    for k, rs in scores.items():
        print(
            "selected",
            k,
            len(rs),
            "mean reward/prefill/cost/net/teacher",
            *[
                round(mean(v), 4)
                for v in [
                    [mean(x for x in r["rewards"] if x is not None) for r in rs],
                    [r["delta"] for r in rs],
                    [0.01 * len(r["context"]) for r in rs],
                    [
                        0.5 * max(-0.5, min(0.5, r["delta"])) - 0.01 * len(r["context"])
                        for r in rs
                    ],
                    [r["teacher"] for r in rs],
                ]
            ],
        )
    val = [
        r
        for r in map(json.loads, (root / "step-05/validation-rows.jsonl").open())
        if r["status"] == "paired" and r["context"]
    ]
    print(
        "val selected", len(val), Counter(r["rewards"][0] - r["baseline"] for r in val)
    )


if __name__ == "__main__":
    main()
