"""Build a V4 comparison point from the saved step 20 predictions. No optimizer step."""

import json, shutil
from pathlib import Path
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
from training.joint import remote, verdict, D, RUBRIC, V4
from training.eval_review import compare, load
from training.status_rule import manifest, applicable


def main():
    assert V4
    parent = Path("data/paired-wide/step-20")
    dest = D / "step-20"
    dest.mkdir(exist_ok=True)
    assert not (dest / "logged").exists()
    frozen = D / "judge.txt"
    if frozen.exists():
        assert frozen.read_text() == manifest(RUBRIC)
    frozen.write_text(manifest(RUBRIC))
    archive = D / "before-status-check"
    cache = {}
    if (archive / "judge.txt").exists() and (
        archive / "judge.txt"
    ).read_text() == RUBRIC:
        cache = {
            x["key"]: x
            for x in map(
                json.loads, (archive / "step-20/validation-judge-traces.jsonl").open()
            )
        }
    from threading import Lock

    lock = Lock()
    tasks = {x["id"]: x for x in load("validation.json")}
    outputs = json.loads(
        remote("""cd /dev/shm/wide-pair-20-val/predictor && python3 - <<'END'
import glob,json
out={}
for f in glob.glob("out-*.json"):
    data=json.load(open(f))["result"]
    if isinstance(data,dict):
        assert not out.keys() & data.keys()
        out.update(data)
print(json.dumps(out))
END""")
    )
    assert len(outputs) == 2 * len(tasks)
    rows = list(map(json.loads, (parent / "validation-rows.jsonl").open()))

    def grade(r):
        k = r["id"]
        sel = r["context"]

        def get(s, suffix, tag):
            pred = outputs[k + suffix][0]
            if k + tag in cache and not applicable(pred["actions"]):
                record = cache[k + tag]
                with lock, (dest / "validation-judge-traces.jsonl").open("a") as sink:
                    print(json.dumps(record), file=sink)
                return record["score"]
            return verdict(
                tasks[k],
                s,
                outputs[k + suffix][0],
                (dest / "validation-judge-traces.jsonl", k + tag),
            )

        a = get(sel, "", "-0")
        b = get((), "base", "-base") if sel else a
        r.update(
            rewards=[a],
            baseline=b,
            status="paired" if None not in (a, b) else "unscorable",
        )
        return r

    with ThreadPoolExecutor(32) as pool:
        rows = list(pool.map(grade, rows))
    valid = [r for r in rows if r["status"] == "paired"]
    assert len(valid) >= 200
    metrics = {
        "validation/prompts": len(rows),
        "validation/scorable": len(valid),
        "validation/predictor_reward": mean(r["rewards"][0] for r in valid),
        "validation/thread_only": mean(r["baseline"] for r in valid),
        "validation/lift": mean(r["rewards"][0] - r["baseline"] for r in valid),
    }
    (dest / "validation.json").write_text(json.dumps(metrics, indent=2))
    (dest / "validation-rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    for role in ["generator", "predictor"]:
        shutil.copy2(parent / (role + ".pt"), dest / (role + ".pt"))
    (dest / "logged").write_text("Rescored V3 step 20, no optimization\n")
    print(metrics, compare(20)[20]["empty_mismatches"])


if __name__ == "__main__":
    main()
