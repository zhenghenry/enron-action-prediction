"""Check the frozen split, then compare common held-out examples across updates."""

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from training.reward_version import ROOT, score, V4, RUBRIC, HISTORY
from training.history_eval import compare_history
from training.status_rule import manifest


def load(name):
    return json.loads((Path("data/dynamic-high") / name).read_text())


def request(t):
    return json.loads(t["messages"][1]["content"])


def normalize(text):
    return re.sub(r"\W+", "", text.lower())


def check():
    train = load("tasks.json")
    val = load("validation.json")
    assert len(val) == len({r["id"] for r in val}) == 207
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    assert max(request(r)["timestamp"] for r in train) < min(
        request(r)["timestamp"] for r in val
    )
    assert not {normalize(request(r)["incoming"]) for r in train} & {
        normalize(request(r)["incoming"]) for r in val
    }
    for r in val:
        req = request(r)
        assert len(r["candidates"]) == 24
        assert all(m["time"] < req["timestamp"] for m in r["candidates"])
        assert json.loads(r["prompt"][1]["content"])["request"] == req
        assert r["source"] == "direct"
    return {
        "validation_sha256": sha256(
            Path("data/dynamic-high/validation.json").read_bytes()
        ).hexdigest(),
        "months": Counter(request(t)["timestamp"][:7] for t in val),
        "categories": Counter(t["category"] for t in val),
        "employees": len({request(t)["recipient"] for t in val}),
        "strong": sum(t["strong"] for t in val),
    }


def paired(values):
    if not values:
        return {"n": 0}
    grouped = defaultdict(list)
    for employee, v in values:
        grouped[employee].append(v)
    sums = np.array([[sum(v), len(v)] for v in grouped.values()])
    rng = np.random.default_rng(207)
    sampled = (
        rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=5000) @ sums
    )
    return {
        "n": len(values),
        "employees": len(sums),
        "mean": mean(v for _, v in values),
        "employee_bootstrap_95": np.quantile(
            sampled[:, 0] / sampled[:, 1], [0.025, 0.975]
        ).tolist(),
    }


def compare(end, root=ROOT):
    info = check()
    assert (
        info["validation_sha256"]
        == "af4d3de4693c5a81d3bebc469a19ba9a54fa9f0c5ff57469ce912a3ac6c3dba5"
    )
    tasks = {r["id"]: r for r in load("validation.json")}
    info["rubric_sha256"] = sha256((root / "judge.txt").read_bytes()).hexdigest()
    assert (root / "judge.txt").read_text() == (
        manifest(RUBRIC) if V4 else Path("training/judge_v3.txt").read_text()
    )
    history = {}
    start = 20 if V4 else 5
    for n in range(start, end + 1, 5):
        step = root / f"step-{n:02d}"
        assert (step / "logged").exists() and (step / "validation.json").exists()
        rows = [
            json.loads(l)
            for l in (step / "validation-rows.jsonl").read_text().splitlines()
        ]
        assert len(rows) == len(tasks) and {r["id"] for r in rows} == tasks.keys()
        trace = {
            x["key"]: x
            for x in map(
                json.loads,
                (step / "validation-judge-traces.jsonl").read_text().splitlines(),
            )
        }
        for r in rows:
            if "rewards" not in r:
                continue
            entries = [("-0", r["rewards"][0])]
            if not HISTORY or n == 20:
                entries.append(("-base", r["baseline"]))
            for suffix, v in entries:
                verdict = trace.get(
                    r["id"] + ("-0" if V4 and not r["context"] else suffix)
                )
                if verdict:
                    assert score(verdict["verdict"]) == v
                else:
                    assert v in (0, None)
        valid = {r["id"]: r for r in rows if r["status"] == "paired"}
        history[n] = valid

        def contrast(ids, fn):
            return paired(
                [(request(tasks[k])["recipient"], fn(k)) for k in sorted(ids)]
            )

        if HISTORY and n > 20:
            info[n] = compare_history(n, rows, history, contrast, tasks)
            continue

        def lift(k, valid=valid):
            return valid[k]["rewards"][0] - valid[k]["baseline"]

        result = {
            "paired": len(valid),
            "excluded": len(rows) - len(valid),
            "lift": contrast(valid, lift),
            # With no retrieved mail the policy inputs are identical. Keep raw
            # scores for reproducibility and isolate this source of sampling noise.
            "lift_zeroed_empty": contrast(
                valid, lambda k, v=valid, diff=lift: diff(k) if v[k]["context"] else 0
            ),
            "lift_selected": contrast(
                [k for k, r in valid.items() if r["context"]], lift
            ),
            "empty_mismatches": sum(
                not r["context"] and lift(k) != 0 for k, r in valid.items()
            ),
        }
        for label in ["strong", "scheduling", "information", "approval", "task"]:
            subset = [
                k
                for k in valid
                if (
                    tasks[k]["strong"]
                    if label == "strong"
                    else tasks[k]["category"] == label
                )
            ]
            result[label] = contrast(subset, lift)
        for prev in sorted(p for p in {start, n - 5} if start <= p < n):
            common = valid.keys() & history[prev].keys()
            for metric in ["rewards", "baseline"]:

                def delta(k, p=prev, m=metric, v=valid):
                    def get(row):
                        return row[m][0] if m == "rewards" else row[m]

                    return get(v[k]) - get(history[p][k])

                result[f"{metric}_change_since_{prev}"] = contrast(common, delta)
        info[n] = result
    return info


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
