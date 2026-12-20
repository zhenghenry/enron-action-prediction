"""New predictor results, keeping all prior predictions for comparison."""

import json
from concurrent.futures import ThreadPoolExecutor

from predict import infer
from signal_pilot import load, modes, root, student


def main(conditions=None):
    directory = root / "thinking"
    directory.mkdir(exist_ok=True)
    jobs = []
    required = {r["id"] for r in load(root / "scored.jsonl")}
    if conditions is None and root.name == "native":
        main(modes)
        main(["generator"])
        return
    conditions = conditions or ["generator", *modes]
    for m in conditions:
        for row in load(
            (root / "generator" if m == "generator" else root) / f"{m}.jsonl"
        ):
            if row["id"] in required:
                jobs.append((m, row))
    assert len(jobs) == 20 * len(conditions)
    path = directory / (
        "generator-only.jsonl" if conditions == ["generator"] else "predictions.jsonl"
    )
    done = {(r["mode"], r["id"]) for r in load(path)} if path.exists() else set()

    def one(job):
        m, row = job
        return dict(infer(row, student, 18765), mode=m)

    with ThreadPoolExecutor(32) as ex, path.open("a") as f:
        for r in ex.map(one, [j for j in jobs if (j[0], j[1]["id"]) not in done]):
            print(json.dumps(r), file=f, flush=True)


if __name__ == "__main__":
    main()
