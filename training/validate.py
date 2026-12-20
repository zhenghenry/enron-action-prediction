"""Fixed, paired evaluation, never use a training std filter."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from training.batch_score import score
from rewards import rewards


def validate(step, folder, tasks, cache, remote, base, env):
    started = time.monotonic()
    tmp = f"/dev/shm/enron-validation-{step}"
    remote(
        f"mkdir -p {tmp} && cd {tmp} && cp {base}/step-{step}.pt previous.pt && cat > in-eval.json",
        json.dumps(
            [
                dict(id=k, prompt=r["prompt"], count=len(r["candidates"]))
                for k, r in tasks.items()
            ]
        ),
    )
    choices = json.loads(
        remote(
            f"cd {tmp} && ({env} /venv/main/bin/python {base}/training/batch_rollout.py {step} --validation > rollout.log 2>&1 && cat out-eval.json)"
        )
    )
    assert choices.keys() == tasks.keys()
    selected = {
        k: tuple(sorted(x[0]))
        for k, x in choices.items()
        if len(x) == 1
        and len(set(x[0])) == len(x[0])
        and all(0 <= i < len(tasks[k]["candidates"]) for i in x[0])
    }
    needed = {(k, s) for k, sel in selected.items() for s in [sel, ()]} - cache.keys()

    def run(job):
        k, s = job
        return k, s, score(tasks[k], s)

    with (
        ThreadPoolExecutor(192) as pool,
        (folder.parent / "val-cache.jsonl").open("a") as f,
    ):
        for k, s, r in pool.map(run, sorted(needed)):
            cache[k, s] = r
            print(json.dumps([k, s, r]), file=f, flush=True)
    paired = {}
    for k, s in selected.items():
        if cache[k, s] is None or cache[k, ()] is None:
            continue
        info = dict(id=k, reply=tasks[k]["reply"], target=tasks[k]["target"])
        baseline = dict(cache[k, ()], **info)
        paired[k] = dict(
            selection=s,
            baseline=rewards(baseline, baseline, 0)["student"],
            **rewards(baseline, dict(cache[k, s], **info), len(s)),
        )
    assert paired
    a = list(paired.values())
    stats = {
        "validation/step": step,
        "validation/prompts": len(tasks),
        "validation/scorable": len(a),
        "validation/invalid": len(tasks) - len(selected),
        "validation/unscorable": len(selected) - len(a),
        "validation/predictor_reward": mean(r["student"] for r in a),
        "validation/thread_only_reward": mean(r["baseline"] for r in a),
        "validation/paired_lift": mean(r["student"] - r["baseline"] for r in a),
        "validation/generator_reward": mean(r["generator"] for r in a),
        "validation/selected": mean(r["selected_count"] for r in a),
        "validation/prefill_delta": mean(r["prefill_delta"] for r in a),
        "validation/time_s": time.monotonic() - started,
    }
    (folder / "val-pairs.json").write_text(json.dumps(paired))
    (folder / "validation.json").write_text(json.dumps(stats))
    return stats
