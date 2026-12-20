"""Compare recorded rewards, paired replays and independent semantic review."""

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from training.reward_audit import D, results, select

scores = {"F": 1.0, "M": 0.75, "P": 0.25, "W": 0.0}


def read_rows():
    labels = {}
    notes = {}
    lines = Path("training/audit/labels.txt").read_text().splitlines()
    explanations = Path("training/audit/reply_notes.txt").read_text().splitlines()
    assert len(lines) == len(explanations)
    for line, note in zip(lines, explanations):
        code, *entries = line.split()
        notes[code] = note
        for entry in entries:
            draw, g = entry.split(":")
            labels[code, int(draw)] = g
    replay = {
        x["key"]: x["verdict"]
        for x in map(json.loads, results.read_text().splitlines())
    }
    rows = []
    for i, a in enumerate(select()):
        for j, d in enumerate(a["draws"]):
            g = labels[a["code"], d["draw"]]
            v = replay.get(f"{i}.{j}", {})
            grade = binary = None
            if v.get("scorable"):
                binary = int(
                    v["decision"] == "match" and v["details"] != "contradicted"
                )
                grade = (
                    0
                    if v["details"] == "contradicted" or v["decision"] == "wrong"
                    else 0.25
                    if v["decision"] == "partial"
                    else 0.75
                    if v["details"] == "incomplete"
                    else 1.0
                )
            rows.append(
                {
                    "code": a["code"],
                    "draw": d["draw"],
                    "group": a["status"],
                    "history": len(a["ctx"]["additional_history"]),
                    "original": d["original"],
                    "reference": scores[g],
                    "review_note": notes[a["code"]],
                    "label": g,
                    "binary": binary,
                    "graded": grade,
                    "weight": d["weight"],
                    "subject": a["ctx"]["subject"],
                    "request": a["ctx"]["incoming"],
                    "reply": a["reply"],
                    "prediction": json.dumps(d["actions"], ensure_ascii=False),
                    "reason": v.get("reason", ""),
                    "decision": v.get("decision", ""),
                    "details": v.get("details", ""),
                }
            )
    assert len(rows) == len(labels)
    return rows


def report(rows):
    print("Original by label", Counter((r["original"], r["label"]) for r in rows))
    matched = [r for r in rows if r["graded"] is not None]
    print(
        "Paired",
        len(matched),
        "flips",
        sum(r["binary"] != r["original"] for r in matched),
    )
    print("Graded by label", Counter((r["graded"], r["label"]) for r in matched))
    grouped = defaultdict(list)
    for r in matched:
        grouped[r["code"]].append(r)
    pairs = [
        (a, b)
        for group in grouped.values()
        for a, b in itertools.combinations(group, 2)
        if a["reference"] != b["reference"]
    ]
    for key in ["original", "binary", "graded"]:
        print(
            key,
            "MAE",
            round(np.mean([abs(r[key] - r["reference"]) for r in matched]), 4),
            "MSE",
            round(np.mean([(r[key] - r["reference"]) ** 2 for r in matched]), 4),
            "pair signs",
            Counter(
                int(np.sign((a[key] - b[key]) * (a["reference"] - b["reference"])))
                for a, b in pairs
            ),
        )
    print(
        "changes",
        Counter(
            np.sign(
                abs(r["binary"] - r["reference"]) - abs(r["graded"] - r["reference"])
            )
            for r in matched
        ),
    )
    # Ratio estimates for retained groups. Resample by situation to preserve dependence across updates.
    by_id = defaultdict(list)
    for r in rows:
        if r["group"] == "retain":
            by_id[r["code"].split("-")[1]].append(r)
    rng = np.random.default_rng(4978)
    mult = rng.multinomial(len(by_id), np.full(len(by_id), 1 / len(by_id)), size=5000)

    def estimate(name, choose, fn):
        sums = np.array(
            [
                [
                    sum(r["weight"] * f(r) for r in group if choose(r))
                    for f in (fn, lambda r: 1)
                ]
                for group in by_id.values()
            ]
        )
        boot = mult @ sums
        boot = boot[boot[:, 1] > 0]
        print(
            name,
            round(sums[:, 0].sum() / sums[:, 1].sum(), 4),
            np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).round(4),
        )

    estimate("wrong rewarded", lambda r: r["original"], lambda r: r["label"] == "W")
    estimate(
        "wrong or partial rewarded",
        lambda r: r["original"],
        lambda r: r["reference"] < 0.75,
    )
    estimate(
        "rejected good", lambda r: not r["original"], lambda r: r["reference"] >= 0.75
    )
    estimate(
        "graded minus binary MAE",
        lambda r: r["graded"] is not None,
        lambda r: abs(r["graded"] - r["reference"]) - abs(r["binary"] - r["reference"]),
    )
    for key in ("original", "binary", "graded"):
        estimate(
            key + " weighted MAE",
            lambda r: r["graded"] is not None,
            lambda r, k=key: abs(r[k] - r["reference"]),
        )
    for level in [0, 0.25, 0.5]:

        def ref(r, level=level):
            return level if r["label"] == "P" else r["reference"]

        print(
            "Partial",
            level,
            [
                round(np.mean([abs(r[k] - ref(r)) for r in matched]), 4)
                for k in ["binary", "graded"]
            ],
        )
    with (D / "audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    template = Path("training/audit/report.html.in")
    if template.exists():
        (D / "index.html").write_text(
            template.read_text().replace(
                "__ROWS__", json.dumps(rows).replace("<", r"\u003c")
            )
        )


if __name__ == "__main__":
    report(read_rows())
