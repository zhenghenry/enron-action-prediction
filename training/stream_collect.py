"""Bounded, on-policy generation and judging. Commit in seeded order without a chunk barrier."""

import json, time
from concurrent.futures import ThreadPoolExecutor
from training.reward_version import PREFIX, V4, HISTORY, JUDGE_CONCURRENCY
from training.feed import inputs
from training.predictor_groups import BATCH, Group
from training.paired import teacher_score, matched_teacher


def collect(tasks, workers, folder, wb, step, remote, base, verdict, progress):
    path = folder / "rows.jsonl"
    rows = list(map(json.loads, path.open())) if path.exists() else []
    assert [r["id"] for r in rows] == [t["id"] for t in tasks[: len(rows)]]
    retained = sum(
        r["status"] == "retain" and not r.get("replay_missing") for r in rows
    )
    first = len(rows)
    selected = workers["selections"]["result"]
    pending = {}
    reserves = set()
    order = {t["id"]: i for i, t in enumerate(tasks)}
    seen = set()
    pos = len(rows)
    start = time.monotonic()
    latest = 0
    command = f"cd /dev/shm/{PREFIX}{step} && python3 {base}/training/stream_io.py"
    ledger = folder / "judgments.jsonl"
    cache = (
        {key: val for key, val in map(json.loads, ledger.open())}
        if ledger.exists()
        else {}
    )
    with (
        ThreadPoolExecutor(JUDGE_CONCURRENCY) as pool,
        ledger.open("a") as scores,
        path.open("a") as sink,
    ):
        while retained < BATCH:
            additions = []
            # Limit work in flight as the step fills. Each prompt can supply at most one group.
            while len(pending) < min(28, BATCH - retained) and pos < len(tasks):
                t = tasks[pos]
                k = t["id"]
                try:
                    r = inputs(t, selected[k][0], pos)
                except ValueError:
                    pending[k] = {"task": t, "invalid": True}
                else:
                    pending[k] = {
                        "task": t,
                        "sel": tuple(sorted(selected[k][0])),
                        "pred": {},
                        "jobs": {},
                    }
                    if k not in reserves:
                        additions.append(r)
                pos += 1
            if not pending:
                raise RuntimeError("Insufficient mixed groups for paired update")
            # Bound speculative decoding near the end by observed filter losses.
            # Only admit predictions to the judge when a slot actually opens.
            if len(rows) >= 12:
                rejected = sum(r["status"] != "retain" for r in rows)
                extra = min(
                    12,
                    round((BATCH - retained) * rejected / max(1, len(rows) - rejected)),
                )
                for i in range(pos, min(len(tasks), pos + extra)):
                    t = tasks[i]
                    k = t["id"]
                    if k not in reserves:
                        try:
                            job = inputs(t, selected[k][0], i)
                        except ValueError:
                            continue
                        reserves.add(k)
                        additions.append(job)
            data = json.dumps({"add": additions, "seen": list(seen)})
            for i in range(6):
                try:
                    reply = json.loads(remote(command, data))
                    break
                except Exception:
                    if i == 5:
                        raise
                    time.sleep(2**i)
            for uid, v in sorted(
                reply["finished"].items(), key=lambda pair: order[pair[0].split("-")[0]]
            ):
                k, tag = uid.split("-")
                if k not in pending:
                    if k in {r["id"] for r in rows}:
                        seen.add(uid)
                    continue
                x = pending[k]
                seen.add(uid)
                if tag in ("base", "plus"):
                    x[tag] = v
                else:
                    j = tag
                    if HISTORY and tag.startswith("c"):
                        raise ValueError("Stale control")
                    if not tag.startswith("c"):
                        x["pred"][int(tag)] = v
                    else:
                        x.setdefault("controls", set()).add(int(tag[1:]))
                    if uid not in cache:
                        x["jobs"][j] = pool.submit(
                            verdict,
                            x["task"],
                            () if tag.startswith("c") else x["sel"],
                            v,
                            (folder / "judge-traces.jsonl", uid),
                        )
            for k, x in pending.items():
                for j, future in list(x.get("jobs", {}).items()):
                    if future.done():
                        uid = k + "-" + str(j)
                        cache[uid] = future.result()
                        print(json.dumps([uid, cache[uid]]), file=scores, flush=True)
                        del x["jobs"][j]
            committed = 0
            for k, x in list(pending.items()):
                item = dict(
                    id=k,
                    category=x["task"]["category"],
                    status="invalid",
                    pred_s=0,
                    gen_s=0,
                    prefill_s=0,
                )
                if not x.get("invalid"):
                    if (
                        len(x["pred"]) < 32
                        or x["jobs"]
                        or (
                            V4
                            and not HISTORY
                            and x["sel"]
                            and len(x.get("controls", ())) != 32
                        )
                        or (x["sel"] and not {"plus", "base"} <= x.keys())
                    ):
                        break
                    delta = x["plus"] - x["base"] if x["sel"] else 0.0
                    g = Group(
                        k, x["sel"], tuple(cache[k + "-" + str(i)] for i in range(32))
                    )
                    preds = list(x["pred"].values())
                    item.update(
                        **({"actions": [x["pred"][i].get("actions") for i in range(32)]} if HISTORY else {}),
                        context=x["sel"],
                        rewards=g.rewards,
                        status=g.status,
                        delta=delta,
                        tokens=sum(p["tokens"] for p in preds),
                        thinking=sum(p["thinking"] for p in preds),
                        truncated=sum(p["truncated"] for p in preds),
                    )
                    if V4 and not HISTORY:
                        controls = (
                            tuple(cache[k + "-c" + str(i)] for i in range(32))
                            if g.context
                            else g.rewards
                        )
                        item.update(matched_teacher(g, controls, delta))
                    elif g.valid:
                        item["teacher"] = teacher_score(g, delta)
                    retained += int(g.status == "retain")
                print(json.dumps(item), file=sink, flush=True)
                rows.append(item)
                del pending[k]
                committed += 1
            if committed or time.monotonic() - latest > 25:
                print(
                    "update",
                    step,
                    "attempted",
                    len(rows),
                    "retained",
                    retained,
                    "in flight",
                    len(pending),
                    "judged",
                    len(cache),
                    flush=True,
                )
                wb.summary.update(
                    dict(
                        progress(rows),
                        **{
                            "progress/retained_for_update": retained,
                            "progress/in_flight": len(pending),
                            "progress/stream_judgments": len(cache),
                        },
                    )
                )
                latest = time.monotonic()
            if retained < BATCH and not committed:
                time.sleep(1.5)
    if rows:
        rows[-1]["reserve_count"] = len(reserves - {r["id"] for r in rows})
    active = max((x["active"] for x in reply["workers"].values()), default=0)
    if len(rows) > first:
        rows[-1]["pred_s"] = min(time.monotonic() - start, active)
    return rows
