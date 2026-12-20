"""Regrade archived predictions using frozen blind labels, without changing training."""

from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from signal_pilot import judge
from training.reward_version import score
from training.status_rule import instructions, applicable


def main():
    rubric = Path("training/judge_v4.txt").read_text()

    def grade(r):
        if r["case"] in cache and not applicable(r["prediction"]):
            return cache[r["case"]]
        try:
            v, _ = judge(
                r["request"],
                r["reply"],
                r["prediction"],
                rubric=instructions(rubric, r["prediction"]),
            )
            return score(v)
        except ValueError:
            return None

    with ThreadPoolExecutor(32) as pool:
        for n in [20, 15, 10, 5]:
            path = Path(f"data/paired-wide/audit-{n:02d}")
            labels = json.loads(next(path.glob("blind-*.json")).read_text())

            def read(tag):
                return [
                    json.loads(l)
                    for f in sorted(path.glob("*-" + tag + ".jsonl"))
                    for l in f.open()
                ]

            prev = Path("data/paired-v4/before-status-check")
            cache = (
                json.loads((prev / f"calibration-{n}.json").read_text())
                if (prev / "judge.txt").exists()
                and (prev / "judge.txt").read_text() == rubric
                else {}
            )
            ref = {x["case"]: x["reward"] for x in read("verdicts")}
            rows = [
                x
                for x in read("blind")
                if x["case"] in labels
                and ref[x["case"]] != None
                and labels[x["case"]] != None
            ]
            out = dict(zip([r["case"] for r in rows], pool.map(grade, rows)))
            Path(f"data/paired-v4/calibration-{n}.json").write_text(
                json.dumps(out, indent=2)
            )
            for name, d in [("V3", ref), ("V4", out)]:
                valid = [k for k in out if d[k] != None]
                print(
                    n,
                    name,
                    len(valid),
                    sum(labels[k] == d[k] for k in valid),
                    sum((labels[k] >= 0.75) == (d[k] >= 0.75) for k in valid),
                    sum(abs(labels[k] - d[k]) for k in valid),
                    flush=True,
                )


if __name__ == "__main__":
    main()
