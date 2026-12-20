"""Synchronized experiment. One context selection, 32 predictor responses per situation."""

import hashlib, json, os, random, shlex, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from threading import Lock
from training import h200_judge
from training.paired import request, teacher_score
from training.predictor_groups import Group, summarize, batch, BATCH
from training.times import measure, spans, occupied
from training.track import PROJECT, gql, key
from signal_pilot import judge
from training.history_policy import required_prompt, valid as valid_selection
from training.history_eval import summarize_history
from training.status_rule import instructions, manifest

from training.selection_metrics import summarize_choices, training_choices
from training.reward_version import (
    GRADED,
    PREFIX,
    ROOT,
    RUBRIC,
    RUN_ID,
    score,
    V4,
    HISTORY,
    JUDGE_CONCURRENCY,
    SHORT_JUDGE,
    FIRST,
    LAST,
)

D = ROOT
FAST = HISTORY and os.getenv("PAIRED_DP") == "1"
SHARE = int(os.getenv("HELPER_PCT", "30"))
BUDGET = int(os.getenv("PACK_TOKENS", "12288"))
SELECTOR_TOP_P = float(os.environ.get("SELECTOR_TOP_P", "0.8"))
assert SELECTOR_TOP_P in (0.8, 1.0)
BASE = (
    "/workspace/enron/history-v4"
    if HISTORY
    else "/workspace/enron/lift-v4"
    if V4
    else "/workspace/enron/dynamic"
)
ROLES = ("generator", "predictor")
SSH = shlex.split(os.environ.get("H200_SSH", "ssh"))
SSH[1:1] = ["-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=6"]


def remote(cmd, body=None, raw=False):
    res = subprocess.run(
        SSH + [cmd],
        input=body,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not raw,
        check=True,
    )
    return res.stdout


def parallel(fn):
    with ThreadPoolExecutor(2) as pool:
        return dict(zip(ROLES, pool.map(fn, ROLES)))


class Worker:
    def __init__(self, role, step, evaluation=False):
        self.role = role
        self.step = step
        self.gpu = ROLES.index(role)
        self.folder = (
            f"/dev/shm/{PREFIX}{step}" + ("-val" if evaluation else "") + "/" + role
        )
        self.env = f"export REQUIRE_HISTORY={int(HISTORY)} SELECTOR_TOP_P={SELECTOR_TOP_P} CUDA_VISIBLE_DEVICES={self.gpu} HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONPATH=/workspace/enron/check:{BASE}/training; "
        self.evaluation = evaluation
        self.source = step if evaluation else step - 1

    def run(self, cmd, body=None):
        return remote(f"cd {self.folder} || exit 1; " + cmd, body)

    def start(self, checkpoint=None):
        remote("mkdir -p " + self.folder)
        checkpoint = checkpoint or f"{BASE}/{PREFIX}{self.source}/{self.role}.pt"
        prev = f"cp {checkpoint} previous.pt || exit 2;" if self.source else ""
        mode = (
            "--continuous" if self.role == "predictor" and not self.evaluation else ""
        )
        self.run(f"""if [ -f pid ] && kill -0 $(cat pid) 2>/dev/null && ps -p $(cat pid) -o args=|grep -q joint_worker.py;then exit 0;fi
        rm -f stop ready; {prev} {self.env}
        nohup /venv/main/bin/python {BASE}/training/joint_worker.py {self.role} {self.step} {mode} > worker.log 2>&1 </dev/null & echo $! > pid; sleep 1""")

    def job(self, rows, prefill=False):
        body = json.dumps(
            dict(rows=rows, prefill=prefill, eval=self.evaluation), sort_keys=True
        )
        tag = hashlib.sha256(body.encode()).hexdigest()[:20]
        result = f"out-{tag}.json"
        script = f"""cat > pending-{tag}
        if ! test -f {result} && ! test -f in-{tag}.json; then mv pending-{tag} in-{tag}.json;else rm -f pending-{tag};fi
        while ! test -e {result};do kill -0 $(cat pid) 2>/dev/null || exit 3; sleep 1;done
        cat {result}"""
        for attempt in range(5):
            try:
                return json.loads(self.run(script, body))
            except subprocess.CalledProcessError as ex:
                if ex.returncode != 255 or attempt == 4:
                    raise
                time.sleep(4)

    def stop(self):
        self.run(
            "touch stop; while ps -p $(cat pid) -o args= | grep -q joint_worker.py;do sleep 1;done"
        )

    def train_replica(self, rank, job, share, budget):
        assert self.role == "predictor" and rank in ("primary", "helper")
        env = (
            self.env.replace("CUDA_VISIBLE_DEVICES=1", "CUDA_VISIBLE_DEVICES=0")
            if rank == "helper"
            else self.env
        )
        log = "helper.log" if rank == "helper" else "train.log"
        self.run(
            f"{env} . /workspace/enron/mcore/env.sh; export PYTHONPATH=$PYTHONPATH:/workspace/enron/check OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1 REPLICA={rank} HELPER_PCT={share} PACK_TOKENS={budget} PAIR_JOB={job}; /venv/main/bin/python {BASE}/training/joint_train.py predictor > {log} 2>&1"
        )
        if rank == "primary":
            return json.loads(self.run("cat metrics.json"))

    def train(self, groups):
        self.run("cat > groups.json", json.dumps(groups))
        self.run(
            f"{self.env} . /workspace/enron/mcore/env.sh; export PYTHONPATH=$PYTHONPATH:/workspace/enron/check OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=1; /venv/main/bin/python {BASE}/training/joint_train.py {self.role} > train.log 2>&1"
        )
        return json.loads(self.run("cat metrics.json"))


_trace_lock = Lock()


def verdict(task, sel, pred, trace=None):
    if pred["truncated"] or not pred["actions"]:
        return 0
    for i in range(8):
        try:
            with measure("judge"):
                j, _ = judge(
                    json.loads(request(task, sel)[1]["content"]),
                    task["reply"],
                    pred["actions"],
                    rubric=instructions(RUBRIC, pred["actions"]) if V4 else RUBRIC,
                    **({"compact": True} if SHORT_JUDGE else {}),
                )
            break
        except ValueError:
            if V4 and trace is not None:
                path, uid = trace
                with (
                    _trace_lock,
                    (path.parent / (path.stem + "-invalid.jsonl")).open("a") as sink,
                ):
                    print(
                        json.dumps(
                            {"key": uid, "reason": "invalid judge output after retries"}
                        ),
                        file=sink,
                    )
            return None
        except OSError:
            if i == 7:
                raise
            time.sleep(min(30, 2**i))

    value = score(j, graded=GRADED)
    if GRADED and trace is not None:
        path, uid = trace
        with _trace_lock, path.open("a") as sink:
            print(json.dumps({"key": uid, "verdict": j, "score": value}), file=sink)
    return value


def generate(tasks, workers, evaluation):
    gen = workers["generator"]
    pred = workers["predictor"]
    if "selections" in workers:
        gs = workers["selections"]
    else:
        gs = gen.job(
            [
                dict(
                    id=t["id"],
                    messages=required_prompt(t["prompt"]) if HISTORY else t["prompt"],
                    count=len(t["candidates"]),
                    n=1,
                )
                for t in tasks
            ]
        )
    pref = []
    requests = []
    context = {}
    for t in tasks:
        k = t["id"]
        sel = gs["result"][k][0]
        if HISTORY and not valid_selection(sel, len(t["candidates"])):
            raise ValueError("Missing or invalid history")
        if len(set(sel)) != len(sel) or any(
            type(i) != int or not 0 <= i < len(t["candidates"]) for i in sel
        ):
            continue
        context[k] = tuple(sorted(sel))
        messages = request(t, context[k])
        requests.append(dict(id=k, messages=messages, n=1 if evaluation else 32))
        pref.extend(
            dict(messages=m, target=t["target"]) for m in [request(t, ()), messages]
        )
        if evaluation and not HISTORY and (not V4 or context[k]):
            requests.append(dict(id=k + "base", messages=request(t, ()), n=1))
    if not requests:
        return {}, {}, gs["seconds"], 0, 0
    pf = pred.job(pref, True)
    delta = {
        k: (pf["result"][2 * i + 1] - pf["result"][2 * i] if context[k] else 0.0)
        for i, k in enumerate(context)
    }
    if "second" in workers and len(requests) > 1 and not evaluation:
        cut = (len(requests) + 1) // 2
        second = workers["second"]
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(pred.job, requests[:cut])
            b = pool.submit(second.job, requests[cut:])
            ps = a.result()
            other = b.result()
        # Place all retained replay files next to the predictor trainer.
        names = [r["id"] + ".pt" for r in requests[cut:]]
        second.run(
            "set -e; for f in "
            + " ".join(names)
            + f';do if [ -f "$f" ];then mv "$f" {pred.folder}/;fi; test -s {pred.folder}/"$f";done'
        )
        ps["result"].update(other["result"])
        ps["seconds"] = max(ps["seconds"], other["seconds"])
    else:
        ps = pred.job(requests)
    return (
        {k: (context[k], delta[k]) for k in context},
        ps["result"],
        0 if "selections" in workers else gs["seconds"],
        ps["seconds"],
        pf["seconds"],
    )


def collect(tasks, workers, folder, wb, step, evaluation=False):
    path = folder / ("validation-rows.jsonl" if evaluation else "rows.jsonl")
    rows = list(map(json.loads, path.open())) if path.exists() else []
    assert [r["id"] for r in rows] == [t["id"] for t in tasks[: len(rows)]]
    pos = len(rows)
    retained = sum(r.get("status") == "retain" for r in rows)
    with (
        ThreadPoolExecutor(1) as gen,
        ThreadPoolExecutor(JUDGE_CONCURRENCY if HISTORY else 36) as judges,
        path.open("a") as log,
    ):
        pending = None
        while (
            (evaluation and pos < len(tasks))
            or pending
            or (not evaluation and retained < BATCH)
        ):

            def issue(size):
                nonlocal pos
                chunk = tasks[pos : pos + size]
                assert chunk, "Not enough groups with nonzero predictor reward variance"
                pos += len(chunk)
                return chunk, gen.submit(generate, chunk, workers, evaluation)

            if pending is None:
                pending = issue(32 if evaluation else min(12, BATCH - retained))
            chunk, future = pending
            contexts, predictions, gs, ps, fs = future.result()
            remaining = (
                len(tasks) - pos if evaluation else BATCH - retained - len(chunk)
            )
            pending = (
                issue(min(32 if evaluation else 12, remaining))
                if remaining > 0 and pos < len(tasks)
                else None
            )
            jobs = {}
            for t in chunk:
                k = t["id"]
                if k not in contexts:
                    continue
                sel, _ = contexts[k]
                jobs[k] = [
                    judges.submit(
                        verdict,
                        t,
                        sel,
                        p,
                        (folder / "validation-judge-traces.jsonl", f"{k}-{j}")
                        if evaluation
                        else None,
                    )
                    for j, p in enumerate(predictions[k])
                ]
                if evaluation and not HISTORY and (not V4 or sel):
                    jobs[k + "base"] = [
                        judges.submit(
                            verdict,
                            t,
                            (),
                            predictions[k + "base"][0],
                            (folder / "validation-judge-traces.jsonl", k + "-base"),
                        )
                    ]
            dropped = []
            for i, t in enumerate(chunk):
                k = t["id"]
                item = dict(
                    id=k,
                    category=t["category"],
                    status="invalid",
                    gen_s=gs if i == 0 else 0,
                    pred_s=ps if i == 0 else 0,
                    prefill_s=fs if i == 0 else 0,
                )
                if k in contexts:
                    sel, delta = contexts[k]
                    scores = [f.result() for f in jobs[k]]
                    item.update(
                        context=sel,
                        rewards=scores,
                        delta=delta,
                        tokens=sum(p["tokens"] for p in predictions[k]),
                        thinking=sum(p["thinking"] for p in predictions[k]),
                        truncated=sum(p["truncated"] for p in predictions[k]),
                    )
                    if evaluation and HISTORY:
                        item["actions"] = [p.get("actions") for p in predictions[k]]
                        item["status"] = (
                            "scored" if scores[0] is not None else "unscorable"
                        )
                    elif evaluation:
                        base = (
                            scores[0]
                            if V4 and not sel
                            else jobs[k + "base"][0].result()
                        )
                        item.update(
                            baseline=base,
                            status="paired"
                            if None not in scores + [base]
                            else "unscorable",
                        )
                    else:
                        group = Group(k, sel, tuple(scores))
                        item["status"] = group.status
                        if group.status != "unscorable":
                            item["teacher"] = teacher_score(group, delta)
                        if group.status == "retain":
                            retained += 1
                        else:
                            dropped.append(k + ".pt")
                print(json.dumps(item), file=log, flush=True)
                rows.append(item)
            if dropped:
                workers["predictor"].run("rm -f " + " ".join(dropped))
            print(
                "step",
                step,
                "validation" if evaluation else "training",
                "attempted",
                len(rows),
                "retained",
                retained,
                flush=True,
            )
            if not evaluation:
                metrics = progress(rows)
                for name, value in metrics.items():
                    wb.summary[name] = value
                wb.summary["progress/collecting_update"] = step
    return rows


def asgroups(rows):
    return [
        Group(r["id"], tuple(r["context"]), tuple(r["rewards"]))
        for r in rows
        if "rewards" in r
    ]


def progress(rows):
    m = summarize(asgroups(rows))
    m.update(
        {
            "sampling/invalid": sum(r["status"] == "invalid" for r in rows),
            "sampling/total": len(rows),
        }
    )
    return {"progress/" + k.split("/")[-1]: v for k, v in m.items()}


def trainstep(step, workers, rows, folder):
    groups = asgroups(rows)
    missing = {r["id"] for r in rows if r.get("replay_missing")}
    eligible = [g for g in groups if g.prompt_id not in missing]
    batch(eligible)
    inputs = {
        "generator": {r["id"]: [r["teacher"]] for r in rows if "teacher" in r},
        "predictor": {g.prompt_id: g.rewards for g in eligible if g.status == "retain"},
    }
    assert len(inputs["generator"]) > 1 and len(inputs["predictor"]) == BATCH
    dest = f"{BASE}/{PREFIX}{step}"
    published = remote(f"test -d {dest} && echo yes || echo no").strip() == "yes"
    stage = None
    extra = {}
    if published:
        # Recovery after the atomic rename but before the local metrics write.
        result = parallel(
            lambda role: json.loads(
                workers[role].run(f"cmp next.pt {dest}/{role}.pt && cat metrics.json")
            )
        )
    elif FAST:
        from training.overlap import update

        next_worker = (
            Worker("generator", step + 1)
            if step < LAST and not (D / "STOP_AFTER_STEP").exists()
            else None
        )
        result, stage, extra = update(
            workers, inputs, step, folder, next_worker, SHARE, BUDGET
        )
    else:
        result = parallel(lambda role: workers[role].train(inputs[role]))
    metrics = summarize(groups)
    metrics.update(extra)
    metrics["sampling/missing_replay"] = len(missing)
    metrics["sampling/unused_reserves"] = rows[-1].get("reserve_count", 0)
    metrics["sampling/retained_draws"] = sum(
        len(g.valid) for g in eligible if g.status == "retain"
    )
    metrics["sampling/retained_partial_groups"] = sum(
        len(g.valid) < 32 for g in eligible if g.status == "retain"
    )
    metrics["sampling/retained_masked_draws"] = (
        32 * BATCH - metrics["sampling/retained_draws"]
    )
    metrics["predictor/reward"] = summarize(eligible)["predictor/reward"]
    for role, stats in result.items():
        for name, v in stats.items():
            metrics[role + "/" + name.removeprefix("teacher/")] = v
        ckpt = remote(f"cat {workers[role].folder}/next.pt", raw=True)
        assert len(ckpt) > 100000
        (folder / (role + ".pt")).write_bytes(ckpt)
    # A single directory rename publishes the pair only after both trainers succeed.
    if not published:
        dest = f"{BASE}/{PREFIX}{step}"
        remote(
            f"set -e; mkdir -p {dest}.pending; "
            + "".join(
                f"cp {w.folder}/next.pt {dest}.pending/{r}.pt; "
                for r, w in workers.items()
            )
            + f"test ! -e {dest} && mv {dest}.pending {dest}"
        )
    if stage:
        from training.overlap import promote

        promote(stage, folder, step, remote, dest)
    metrics.update(
        {
            "train/optimizer_step": step,
            "train/predictor_draws": BATCH * 32,
            "train/unmasked_draws": sum(
                v is not None for a in inputs["predictor"].values() for v in a
            ),
            "train/retained_prompts": BATCH,
            "teacher/loss": result["generator"]["teacher/loss"],
            "teacher/reward": mean(v[0] for v in inputs["generator"].values()),
            "teacher/empty_fraction": mean(not g.context for g in groups),
            "teacher/context_cost": mean(0.01 * len(g.context) for g in groups),
            "teacher/prefill_bonus": mean(
                0.5 * max(-0.5, min(0.5, r["delta"])) for r in rows if "teacher" in r
            ),
            "teacher/context_count": mean(len(g.context) for g in groups),
            "teacher/prefill_delta": mean(r["delta"] for r in rows if "teacher" in r),
            "predictor/thinking_count": sum(r.get("thinking", 0) for r in rows),
            "predictor/generated_tokens": sum(r.get("tokens", 0) for r in rows),
            "sampling/invalid": len(rows) - len(groups),
        }
    )
    if HISTORY:
        metrics.update(
            {
                "teacher/control_draws": 0,
                "timing/judge_concurrency": JUDGE_CONCURRENCY,
                "train/compact_judge": int(SHORT_JUDGE),
            }
        )
    if V4 and not HISTORY:
        paired = [r for r in rows if "teacher" in r]
        selected = [r for r in paired if r["context"]]
        metrics.update(
            {
                "teacher/reward_lift": mean(r["reward_lift"] for r in paired),
                "teacher/excluded": len(groups) - len(paired),
                "teacher/context_cost": mean(0.01 * len(r["context"]) for r in paired),
                "teacher/matched_draws": sum(r["paired_count"] for r in selected),
                "teacher/control_draws": 32 * sum(bool(g.context) for g in groups),
            }
        )
        if selected:
            metrics["teacher/selected_lift"] = mean(r["reward_lift"] for r in selected)
    if GRADED:
        valid = [v for g in groups for v in g.valid]
        for value in (0, 0.25, 0.75, 1):
            metrics[f"sampling/reward_{int(value * 100):03d}_fraction"] = valid.count(
                value
            ) / len(valid)
    return metrics


def execute(step, tasks, wb, evaluation=False):
    spans.clear()
    folder = D / f"step-{step:02d}"
    folder.mkdir(exist_ok=True)
    metric_path = folder / ("validation.json" if evaluation else "metrics.json")
    if metric_path.exists():
        return json.loads(metric_path.read_text())
    start = time.monotonic()
    if not evaluation and (folder / "selections.json").exists():
        saved = json.loads((folder / "selections.json").read_text())
        if saved.get("prefetched"):
            from training.overlap import check_stage

            check_stage(saved, step, D / f"step-{step - 1:02d}" / "generator.pt")
            remote(
                f"cmp /dev/shm/{PREFIX}{step}/generator/previous.pt {BASE}/{PREFIX}{step - 1}/generator.pt"
            )
        else:
            start -= saved["seconds"]
    if not evaluation and (folder / "rows.jsonl").exists():
        start -= sum(
            r["pred_s"] + r["prefill_s"]
            for r in map(json.loads, (folder / "rows.jsonl").open())
        )
    workers = {role: Worker(role, step, evaluation) for role in ROLES}
    if not evaluation:
        from training.start_selector import prepare

        if not (folder / "selections.json").exists():
            workers["generator"].start()
            prepare(tasks, workers["generator"], folder)
        workers["selections"] = json.loads((folder / "selections.json").read_text())
        prefetched = workers["selections"].get("prefetched", False)
        if HISTORY and (
            not workers["selections"].get("required_history")
            or not all(
                valid_selection(
                    workers["selections"]["result"][t["id"]][0], len(t["candidates"])
                )
                for t in tasks
            )
        ):
            raise RuntimeError("Stale selector output")
        if workers["selections"].get("top_p", 0.8) != SELECTOR_TOP_P:
            raise RuntimeError("Saved selections do not match generator sampling")
        pool_stats = summarize_choices(
            (d[0] for d in workers["selections"]["result"].values()), "generator/pool"
        )
        wb.summary.update(
            {"progress/" + k.split("/")[-1]: v for k, v in pool_stats.items()}
        )
        print("generator pool", step, pool_stats, flush=True)
        if not h200_judge.ACTIVE:
            second = Worker("predictor", step)
            second.folder += "-second"
            second.env = second.env.replace(
                "CUDA_VISIBLE_DEVICES=1", "CUDA_VISIBLE_DEVICES=0"
            )
            workers["second"] = second
            second.start()
        workers["predictor"].start()
    elif h200_judge.ACTIVE:
        # Run the fixed evaluation selector before GPU 0 hosts the judge.
        from training.start_selector import prepare

        vf = folder / "validation-selector"
        vf.mkdir(exist_ok=True)
        if not (vf / "selections.json").exists():
            workers["generator"].start()
            prepare(tasks, workers["generator"], vf)
        workers["selections"] = json.loads((vf / "selections.json").read_text())
        workers["predictor"].start()
    else:
        parallel(lambda role: workers[role].start())
    tunnel = None
    if h200_judge.ACTIVE:
        os.environ["JUDGE_PORT"] = str(h200_judge.PORT)
        h200_judge.start(remote)
        tunnel = h200_judge.connect(SSH)
        print("Frozen judge ready on H200", h200_judge.REVISION, flush=True)
    try:
        if evaluation:
            rows = collect(tasks, workers, folder, wb, step, True)
            if HISTORY and step == 25:
                from training.cap_comparison import run as compare_caps

                cap_metrics = compare_caps(tasks, workers, folder, rows, verdict)
        else:
            from training.stream_collect import collect as stream

            rows = stream(
                tasks, workers, folder, wb, step, remote, BASE, verdict, progress
            )
    finally:
        if h200_judge.ACTIVE:
            if tunnel is not None:
                tunnel.terminate()
                tunnel.wait(timeout=20)
            h200_judge.stop(remote)
            workers["predictor"].stop()
            selection_time = workers.pop("selections")["seconds"]
        elif not evaluation:
            workers["second"].stop()
            workers["predictor"].stop()
            selection_time = workers.pop("selections")["seconds"]
            workers.pop("second")
        else:
            parallel(lambda role: workers[role].stop())
    if evaluation and HISTORY:
        metrics = summarize_history(rows)
        if step == 25:
            metrics.update(cap_metrics)
        metrics["validation/seconds"] = time.monotonic() - start
    elif evaluation:
        valid = [r for r in rows if r["status"] == "paired"]
        assert valid
        selected = [r for r in valid if r["context"]]
        metrics = {
            **summarize_choices(
                (r["context"] for r in rows if "context" in r), "validation/selector"
            ),
            **(
                {
                    "validation/selected_lift": mean(
                        r["rewards"][0] - r["baseline"] for r in selected
                    )
                }
                if selected
                else {}
            ),
            "validation/prompts": len(rows),
            "validation/scorable": len(valid),
            "validation/predictor_reward": mean(r["rewards"][0] for r in valid),
            "validation/thread_only": mean(r["baseline"] for r in valid),
            "validation/lift": mean(r["rewards"][0] - r["baseline"] for r in valid),
            "validation/prefill_delta": mean(r["delta"] for r in valid),
            "validation/seconds": time.monotonic() - start,
        }
    else:
        train_start = time.monotonic()
        metrics = trainstep(step, workers, rows, folder)
        metrics.update(
            training_choices(json.loads((folder / "selections.json").read_text()), rows)
        )
        end = time.monotonic()
        gen = selection_time
        pred = sum(r["pred_s"] for r in rows)
        pf = sum(r["prefill_s"] for r in rows)
        wall = end - start
        metrics.update(
            {
                "timing/step_s": wall,
                "timing/generator_step_s": gen,
                "timing/predictor_step_s": pred,
                "timing/judge_step_s": occupied(spans["judge"]),
                "timing/prefill_s": pf,
                "timing/trainer_idle_s": train_start - start,
                "timing/rollout_idle_s": wall - (0 if prefetched else gen) - pred - pf,
                "timing/generator_idle_s": wall
                - (0 if prefetched else gen)
                - metrics.get("timing/next_selection_s", 0),
                "timing/predictor_idle_s": wall - pred - pf,
                "timing/trainer_step_s": metrics.get(
                    "timing/optimization_s", end - train_start
                ),
                "timing/prefetched": int(prefetched),
                "timing/selector_in_step_s": 0 if prefetched else gen,
            }
        )
    metrics["validation/h200_judge" if evaluation else "train/h200_judge"] = int(
        h200_judge.ACTIVE
    )
    temp = metric_path.with_suffix(".tmp")
    temp.write_text(json.dumps(metrics, allow_nan=False, indent=2))
    temp.replace(metric_path)
    for w in workers.values():
        w.run("rm -f [0-9a-f]*.pt")
    return metrics


def main():
    import wandb

    data = Path("data/dynamic-high")
    training = json.loads((data / "tasks.json").read_text())
    validation = json.loads((data / "validation.json").read_text())
    assert not {r["id"] for r in training} & {r["id"] for r in validation}
    assert all(len(t["id"]) == 64 and t["id"].isalnum() for t in training + validation)
    entity = gql("query {viewer {entity}}")["viewer"]["entity"]
    assert (
        gql(
            "query($e:String!,$p:String!){project(name:$p,entityName:$e){access}}",
            e=entity,
            p=PROJECT,
        )["project"]["access"]
        == "PRIVATE"
    )
    os.environ["WANDB_API_KEY"] = key()
    settings = wandb.Settings(
        console="off",
        disable_code=True,
        disable_git=True,
        disable_job_creation=True,
        x_disable_meta=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
    )
    D.mkdir(exist_ok=True)
    if GRADED:
        frozen = D / "judge.txt"
        definition = manifest(RUBRIC) if V4 else RUBRIC
        if frozen.exists() and frozen.read_text() != definition:
            raise RuntimeError("Refusing to mix judge versions")
        frozen.write_text(definition)
    config = dict(
        scheduling="continuous within paired policy version",
        partial_judgments="mask individual",
        trainer="Megatron Core 0.21 + Bridge 0.8",
        optimizer_offload=False,
        activation_recompute=False,
        generator_draws=1,
        predictor_draws=32,
        predictor_prompts=BATCH,
        steps=LAST,
        first_step=FIRST,
        generator_objective="matched lift + prefill - cost"
        if V4 and not HISTORY
        else "absolute reward + prefill - cost",
        control_draws=32 if V4 and not HISTORY else 0,
        minimum_history=int(HISTORY),
        judge_concurrency=JUDGE_CONCURRENCY,
        short_judge=SHORT_JUDGE,
        validation_interval=5,
        validation_prompts=len(validation),
        optimizer="Muon",
        lr=0.001,
        adapter="PiSSA rank 16 last o_proj per role",
        generator_advantage="leave-one-out batch mean",
        predictor_advantage="GRPO mean, no std norm",
        filter="nonzero predictor std",
        score_centering_topk=128,
        ripo_delta=0.05,
        router_replay="R3",
        predictor_thinking=True,
        generator_thinking=False,
        generator_top_p=SELECTOR_TOP_P,
        generator_top_k=20,
        predictor_top_p=0.95,
        predictor_top_k=20,
        judge="frozen Qwen3.6-27B",
        judge_reward="graded 0/0.25/0.75/1" if GRADED else "binary",
        rubric_sha256=hashlib.sha256(definition.encode()).hexdigest()
        if RUBRIC
        else "legacy",
        model="Qwen3.6-35B-A3B",
    )
    if V4 and not (D / "step-20/logged").exists():
        raise RuntimeError("Missing rescored baseline")
    with wandb.init(
        entity=entity,
        project=PROJECT,
        id=RUN_ID,
        name=RUN_ID,
        resume="allow",
        dir=str(D),
        settings=settings,
        config=config,
    ) as wb:
        wb.config.update(
            {
                "steps": LAST,
                "trainer": "Megatron Core 0.21 + Bridge 0.8",
                "optimizer_offload": False,
                "activation_recompute": False,
            },
            allow_val_change=True,
        )
        wb.summary["train/completed_updates"] = (
            FIRST
            - 1
            + sum((D / f"step-{i:02d}/logged").exists() for i in range(FIRST, LAST + 1))
        )
        print(wb.url, flush=True)
        wb.define_metric("train/optimizer_step")
        for prefix in [
            "teacher",
            "generator",
            "predictor",
            "timing",
            "sampling",
            "validation",
        ]:
            wb.define_metric(prefix + "/*", step_metric="train/optimizer_step")
        if V4 and wb.step <= 20:
            parent = json.loads((D / "step-20/validation.json").read_text())
            if HISTORY:
                parent = {
                    k: v
                    for k, v in parent.items()
                    if k not in ("validation/thread_only", "validation/lift")
                }
            wb.log({**parent, "train/optimizer_step": 20}, step=20)
        for step in range(FIRST, LAST + 1):
            log = D / f"step-{step:02d}" / "logged"
            if log.exists():
                continue
            if HISTORY and step == 61:
                audit = D / "audit-60"
                print("Waiting for post-validation reassessment at step 60", flush=True)
                while not all((audit / f).is_file() for f in ("review.md", "continue")):
                    if (D / "STOP_AFTER_STEP").exists():
                        return
                    time.sleep(10)
                if (D / "STOP_AFTER_STEP").exists():
                    return
            tasks = training.copy()
            random.Random(1000 + step).shuffle(tasks)
            wb.summary["progress/collecting_update"] = step
            resume_rows = log.parent / "rows.jsonl"
            if resume_rows.exists():
                replay = list(map(json.loads, resume_rows.open()))
                wb.summary.update(progress(replay))
            stats = execute(step, tasks, wb)
            if step % 5 == 0:
                stats.update(execute(step, validation, wb, True))
            print("update", step, stats, flush=True)
            history = [
                json.loads(p.read_text()) for p in sorted(
                    D.glob("step-*/metrics.json"), key=lambda p: int(p.parent.name.split("-")[1])
                )
            ]
            for role in ROLES:
                for name in [
                    "reference_kl_fixed_routes",
                    "mismatch/sampler_to_trainer_kl_on_support",
                ]:
                    values = [r[role + "/" + name] for r in history]
                    stats[
                        "diagnostics/" + role + "_" + name.split("/")[-1] + "_max"
                    ] = max(values)
                    if len(values) >= 6:
                        stats[
                            "diagnostics/"
                            + role
                            + "_"
                            + name.split("/")[-1]
                            + "_change"
                        ] = mean(values[-3:]) - mean(values[:3])
            stats["diagnostics/nonzero_reward_steps"] = sum(
                r["sampling/unfiltered_predictor_reward"] > 0 for r in history
            )
            for field in [
                "generator/loss",
                "teacher/reward",
                "generator/pool/empty_fraction",
                "generator/pool/mean_emails",
                "sampling/unfiltered_predictor_reward",
                "predictor/reward",
            ]:
                values = [r[field] for r in history[-5:] if field in r]
                if values:
                    stats[field + "_mean5"] = mean(values)
            wb.log(stats, step=step)
            wb.summary["train/completed_updates"] = step
            log.touch()
            if (D / "STOP_AFTER_STEP").exists():
                break


if __name__ == "__main__":
    main()
