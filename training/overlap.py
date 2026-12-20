"""Run one token-normalized predictor update across two time-staggered replicas."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time
import uuid


def selector_tasks(step):
    tasks = json.loads(Path("data/dynamic-high/tasks.json").read_text())
    random.Random(1000 + step).shuffle(tasks)
    return tasks


def check_stage(data, step, checkpoint):
    if data.get("prefetched") and (
        data["step"] != step
        or data["source_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        or data["tasks_sha256"]
        != hashlib.sha256(Path("data/dynamic-high/tasks.json").read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Staged selection does not match published weights or task pool"
        )


def prepare_next(worker, source, folder, step, job):
    from training.start_selector import prepare

    # Use a unique directory under the current step until both updates commit.
    target = worker.folder
    worker.folder = source.folder.rsplit("/", 1)[0] + "/preselect-" + job
    stage = folder / ("preselect-" + job)
    stage.mkdir()
    worker.start(checkpoint=source.folder + "/next.pt")
    try:
        prepare(selector_tasks(step + 1), worker, stage)
    except Exception:
        worker.stop()
        raise
    data = json.loads((stage / "selections.json").read_text())
    data.update(
        prefetched=True,
        step=step + 1,
        source_sha256=worker.run("sha256sum previous.pt").split()[0],
        tasks_sha256=hashlib.sha256(
            Path("data/dynamic-high/tasks.json").read_bytes()
        ).hexdigest(),
    )
    return worker.folder, target, data


def promote(stage, folder, step, remote, source):
    old, target, data = stage
    nxt = folder.parent / f"step-{step + 1:02d}"
    nxt.mkdir(exist_ok=True)
    check_stage(data, step + 1, folder / "generator.pt")
    # A worker must never consume receipts without the matching selection file.
    remote(
        f"set -e; cmp {old}/previous.pt {source}/generator.pt; mkdir -p {target.rsplit('/', 1)[0]}; test ! -e {target}; mv {old} {target}"
    )
    tmp = nxt / "selections.tmp"
    tmp.write_text(json.dumps(data))
    tmp.replace(nxt / "selections.json")


def update(workers, inputs, step, folder, next_worker, share, budget):
    gen, pred = workers["generator"], workers["predictor"]
    job = uuid.uuid4().hex
    pred.run("cat > groups.json", json.dumps(inputs["predictor"]))
    start = time.monotonic()

    def primary():
        result = pred.train_replica("primary", job, share, budget)
        return result, time.monotonic()

    with ThreadPoolExecutor(1) as pool:
        main = pool.submit(primary)
        try:
            generator = gen.train(inputs["generator"])
            if main.done():
                main.result()
            print("Starting second predictor replica", step, flush=True)
            pred.train_replica("helper", job, share, budget)
        except Exception:
            pred.run(f"touch gradient-{job}.failed")
            raise
        begin = time.monotonic()
        stage = None
        if next_worker is not None and not main.done():
            print("Preparing next selection", step + 1, flush=True)
            stage = prepare_next(next_worker, gen, folder, step, job)
        finish = time.monotonic()
        predictor, end = main.result()
    timings = {
        "timing/next_selection_s": finish - begin if stage else 0,
        "timing/selection_overlap_s": max(0, min(end, finish) - begin) if stage else 0,
        "timing/optimization_s": end - start,
        "timing/predictor_helper_end_s": begin - start,
    }
    return {"generator": generator, "predictor": predictor}, stage, timings
