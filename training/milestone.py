"""Build local, score-blind samples and paired metrics for a five-update review."""

import gzip
import json
import random
import shlex
import sys
from pathlib import Path
from statistics import mean

from training.joint import remote
from training.paired import request
from training.reward_version import SHORT_JUDGE, PREFIX, ROOT, score, FIRST, LAST


def read(path):
    return json.loads(path.read_text())


def draws(rows, seed):
    """Sample both empty and nonempty selections, then pick grade extremes."""
    rng = random.Random(seed)
    output = {}
    for selected in (False, True):
        pool = [
            r
            for r in rows
            if "rewards" in r
            and bool(r["context"]) == selected
            and any(x is not None for x in r["rewards"])
        ]
        rng.shuffle(pool)
        for r in pool[:3]:
            valid = [i for i, v in enumerate(r["rewards"]) if v is not None]
            rng.shuffle(valid)
            valid.sort(key=lambda i: r["rewards"][i])
            output[r["id"]] = list(dict.fromkeys([valid[0], valid[-1]]))
    return output


def fetch(step, ids):
    code = """import json,sys,gzip
from pathlib import Path
out={}
for k,indices in json.loads(sys.stdin.read()).items():
    trace=Path('traces')/(k+'.json.gz')
    t=json.loads(gzip.decompress(trace.read_bytes())) if trace.exists() else None
    for j in indices:
        uid=k+'-'+str(j)
        d=json.loads((Path('results')/(uid+'.json')).read_text())
        out[uid]=[d['actions'],t['responses'][j] if t else None,t['prompt'] if t else None]
sys.stdout.buffer.write(gzip.compress(json.dumps(out).encode()))"""
    return json.loads(
        gzip.decompress(
            remote(
                f"cd /dev/shm/{PREFIX}{step}/stream && python3 -c " + shlex.quote(code),
                json.dumps(ids).encode(),
                raw=True,
            )
        )
    )


def sample_step(n, tasks, folder, validation_sample=False):
    step = ROOT / f"step-{n:02d}"
    prefix = "validation-" if validation_sample else ""
    rows = list(map(json.loads, (step / (prefix + "rows.jsonl")).read_text().splitlines()))
    verdicts = {
        v["key"]: v
        for v in map(json.loads, (step / (prefix + "judge-traces.jsonl")).read_text().splitlines())
    }
    if validation_sample:
        tasks = {t["id"]: t for t in read(Path("data/dynamic-high/validation.json"))}
        pool = [r for r in rows if r.get("actions") and r["actions"][0]]
        sample = random.Random(n + 712).sample(pool, 30)
        choices = {r["id"]: [0] for r in sample}
        fetched = {r["id"] + "-0": [r["actions"][0], None, None] for r in sample}
        (folder / "sample-source.txt").write_text(
            "30 randomly selected resumed validation predictions with parsed actions. "
            "Training traces for steps 61–65 were lost in the host shutdown.\n"
        )
    else:
        choices = draws(rows, n + 712)
        fetched = fetch(n, choices)
    blind = []
    answers = []
    for r in rows:
        k = r["id"]
        if k not in choices:
            continue
        t = tasks[k]
        ctx = request(t, r["context"])[1]["content"]
        sel = set(r["context"])
        for j in choices[k]:
            uid = f"{k}-{j}"
            actions, text, prompt = fetched[uid]
            if prompt is not None and ctx not in prompt:
                raise ValueError("Prompt mismatch")
            if text is not None and actions:
                assert json.loads(text.partition("</think>")[2])["actions"] == actions
            name = f"{n}-{k[:8]}-{j + 1}"
            blind.append(
                {
                    "case": name,
                    "request": json.loads(ctx),
                    "reply": t["reply"],
                    "prediction": actions,
                }
            )
            v = verdicts.get(uid)
            if v is not None:
                assert score(v["verdict"]) == r["rewards"][j] == v["score"]
            answers.append(
                {
                    "case": name,
                    "reward": r["rewards"][j],
                    "judge": v,
                    "delta": r["delta"],
                    "selected": sorted(sel),
                }
            )
            (folder / f"{name}.txt").write_text(text or "Trace unavailable")
        (folder / f"{n}-{k[:8]}-pool.json").write_text(
            json.dumps(
                {
                    "selected": sorted(sel),
                    "menu": json.loads(t["prompt"][1]["content"]),
                    "full": t["candidates"],
                },
                indent=2,
            )
        )
    for label, items in [("blind", blind), ("verdicts", answers)]:
        (folder / f"{n}-{label}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in items)
        )
    return len(blind)


def build(end):
    if end not in range(FIRST + 4, LAST + 1, 5):
        raise ValueError("Expected milestone")
    from training.eval_review import compare

    evaluation = compare(end)
    folder = ROOT / f"audit-{end:02d}"
    folder.mkdir(exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
    tasks = {t["id"]: t for t in read(Path("data/dynamic-high/tasks.json"))}
    trends = []
    for n in range(FIRST, end + 1):
        step = ROOT / f"step-{n:02d}"
        assert (step / "logged").exists()
        stats = read(step / "metrics.json")
        if n % 5 == 0:
            stats.update(read(step / "validation.json"))
        trends.append(stats)
        if end == 65 and PREFIX == "history-v4-" and (ROOT / "recovery-65/incident.md").exists():
            if n == end:
                print(n, sample_step(n, tasks, folder, validation_sample=True), "validation draws")
        elif n > end - 5:
            print(n, sample_step(n, tasks, folder), "draws")
    fields = [
        "generator/loss",
        "teacher/reward",
        "teacher/prefill_bonus",
        "teacher/context_cost",
        "generator/pool/empty_fraction",
        "generator/pool/mean_emails",
        "generator/trained/empty_fraction",
        "predictor/reward",
        "sampling/unfiltered_predictor_reward",
        "sampling/zero_std_fraction",
        "predictor/reference_kl_fixed_routes",
        "generator/reference_kl_fixed_routes",
    ]
    for role in ("generator", "predictor"):
        for metric in (
            "train/learning_rate",
            "train/step_norm",
            "train/step_relative_to_initial_pissa",
            "train/gradient_norm",
            "train/gradient_clipped",
            "mismatch/sampler_to_trainer_kl_on_support",
            "ripo/rejected_fraction",
        ):
            fields.append(f"{role}/{metric}")
    result = {
        "five_step_means": [
            {k: mean(x[k] for x in trends[i : i + 5]) for k in fields}
            for i in range(0, len(trends), 5)
        ],
        "steps": trends,
    }
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
    if SHORT_JUDGE:
        from training.explain_sample import explain

        explain(folder)
    print(folder)


if __name__ == "__main__":
    build(int(sys.argv[1]))
