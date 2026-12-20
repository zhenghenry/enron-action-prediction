"""Paired comparison on the fixed audit, without refitting the review labels."""

import csv
import itertools
import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from training.audit_report import read_rows
from training.reward_audit import D
from training.reward_version import score


def compare(version="v2"):
    new = {
        json.loads(line)["key"]: json.loads(line)["verdict"]
        for line in (D / f"replay-{version}.jsonl").read_text().splitlines()
    }
    rows = read_rows()
    i = -1
    prev = None
    for r in rows:
        if r["code"] != prev:
            i += 1
            j = 0
            prev = r["code"]
        v = new[f"{i}.{j}"]
        r["new"] = score(v)
        r["reason_new"] = v.get("reason", "")
        r["actual"] = v.get("actual", "")
        r["predicted"] = v.get("predicted", "")
        j += 1
    assert len(rows) == len(new) == 220
    paired = [r for r in rows if r["new"] is not None and r["graded"] is not None]
    grouped = defaultdict(list)
    for r in paired:
        grouped[r["code"]].append(r)
    pairs = [
        (a, b)
        for v in grouped.values()
        for a, b in itertools.combinations(v, 2)
        if a["reference"] != b["reference"]
    ]
    print(
        "Paired",
        len(paired),
        "new masks",
        Counter(r["label"] for r in rows if r["new"] is None),
    )
    for key in ["binary", "graded", "new"]:
        errors = [abs(r[key] - r["reference"]) for r in paired]
        print(
            key,
            "MAE",
            round(mean(errors), 4),
            "MSE",
            round(mean(x * x for x in errors), 4),
            "pair ranking",
            Counter(
                int(np.sign((a[key] - b[key]) * (a["reference"] - b["reference"])))
                for a, b in pairs
            ),
        )
        print(
            "by reference",
            {
                g: dict(Counter(r[key] for r in paired if r["label"] == g))
                for g in "FMPW"
            },
        )
        print(
            "old wrong positives",
            Counter(r[key] for r in rows if r["original"] == 1 and r["label"] == "W"),
        )
    print(
        "error reduced/unchanged/increased",
        Counter(
            int(
                np.sign(
                    abs(r["graded"] - r["reference"]) - abs(r["new"] - r["reference"])
                )
            )
            for r in paired
        ),
    )
    clusters = defaultdict(list)
    for r in paired:
        if r["group"] == "retain":
            clusters[r["code"].split("-")[1]].append(r)
    w = np.array(
        [
            [
                sum(r["weight"] * abs(r[k] - r["reference"]) for r in v)
                for k in ["binary", "graded", "new"]
            ]
            + [sum(r["weight"] for r in v)]
            for v in clusters.values()
        ]
    )
    print("weighted MAE binary,graded,new", (w.sum(0)[:3] / w.sum(0)[3]).round(4))
    b = (
        np.random.default_rng(4978).multinomial(
            len(w), np.full(len(w), 1 / len(w)), size=5000
        )
        @ w
    )
    print(
        "new minus old graded bootstrap",
        np.quantile((b[:, 2] - b[:, 1]) / b[:, 3], [0.025, 0.975]).round(4),
    )
    with (D / f"comparison-{version}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows




def dashboard():
    from pathlib import Path

    old = compare("v2")
    current = compare("v3")
    for r, a in zip(current, old):
        assert (r["code"], r["draw"]) == (a["code"], a["draw"])
        r["strict"] = a["new"]
        r["strict_reason"] = a["reason_new"]
    template = Path("training/audit/comparison.html.in").read_text()
    (D / "comparison.html").write_text(
        template.replace("__ROWS__", json.dumps(current).replace("<", r"\u003c"))
    )

if __name__ == "__main__":
    dashboard()
