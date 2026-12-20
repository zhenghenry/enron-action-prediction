"""Fixed predictor and judge, one measurement per distinct prompt + subset."""

import json
import statistics as st
import time
from contextlib import nullcontext
from threading import Lock


from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from predict import infer
from rewards import rewards
from signal_pilot import judge, prefill, student
from training.times import measure

write_lock = Lock()


def score(row, sel):
    msg = [dict(m) for m in row["messages"]]
    situation = json.loads(msg[1]["content"])
    situation["additional_history"] = sorted(
        [row["candidates"][i] for i in sel], key=lambda m: m["time"]
    )
    msg[1]["content"] = json.dumps(situation, ensure_ascii=False)
    pred = None
    verdict = None
    for attempt in range(10):
        try:
            if pred is None:
                with measure("predictor"):
                    pred = infer(dict(id=row["id"], messages=msg), student, 18765)
            if not pred["actions"]:
                return None
            if verdict is None:
                with measure("judge"):
                    verdict, _ = judge(situation, row["reply"], pred["actions"])
            if not verdict["scorable"]:
                return None
            with measure("prefill"):
                lp = prefill(msg, row["target"])
            return dict(
                judge=verdict,
                logp=lp,
                prediction=pred["actions"],
                mode="generator" if sel else "baseline",
            )
        except (KeyError, ValueError, TypeError):
            return None
        except OSError:
            if attempt == 9:
                raise
            time.sleep(min(30, 2**attempt))


def evaluate(tasks, choices, cache, output, workers=None):
    needed = set()
    valid = {}
    for k, group in choices.items():
        assert len(group) == 32
        if any(
            len(set(s)) != len(s)
            or len(s) > 3
            or any(
                type(i) != int or not 0 <= i < len(tasks[k]["candidates"]) for i in s
            )
            for s in group
        ):
            continue
        valid[k] = [tuple(sorted(s)) for s in group]
        needed.update((k, s) for s in valid[k] + [()])
    with (
        nullcontext(workers) if workers is not None else ThreadPoolExecutor(40)
    ) as pool:
        futures = {
            pool.submit(score, tasks[k], s): (k, s)
            for k, s in sorted(needed)
            if (k, s) not in cache
        }
        for i, f in enumerate(as_completed(futures)):
            k, s = futures[f]
            cache[k, s] = f.result()
            with write_lock:
                print(json.dumps([k, s, cache[k, s]]), file=output, flush=True)
            if i % 50 == 49:
                print("scored", i + 1, len(futures), flush=True)
    for k in choices:
        rec = dict(
            id=k,
            category=tasks[k]["category"],
            source=tasks[k]["source"],
            strong=tasks[k]["strong"],
        )
        if k not in valid:
            yield dict(**rec, status="invalid")
            continue

        def get(s):
            return dict(
                cache[k, s], id=k, target=tasks[k]["target"], reply=tasks[k]["reply"]
            )

        group = valid[k]
        if any(cache[k, s] is None for s in group + [()]):
            yield dict(**rec, status="unscorable")
            continue
        base = get(())
        rs = [rewards(base, get(s), len(s)) for s in group]
        g = [r["generator"] for r in rs]
        status = "zero_std" if max(g) == min(g) else "retain"
        yield dict(
            **rec,
            status=status,
            unique=len(set(group)),
            baseline=rewards(base, base, 0)["student"],
            scores=g,
            student=[r["student"] for r in rs],
            prefill=st.mean(r["prefill_delta"] for r in rs),
            count=st.mean(r["selected_count"] for r in rs),
            nll=-st.mean(st.mean(cache[k, s]["logp"]) for s in group),
        )


def summarize(rows):
    counts = Counter(r["status"] for r in rows)
    valid = [r for r in rows if "student" in r]
    kept = [r for r in valid if r["status"] == "retain"]
    out = {
        "sampling/attempted": len(rows),
        "sampling/retained": len(kept),
        "sampling/zero_std": counts["zero_std"],
        "sampling/invalid": counts["invalid"],
        "sampling/unscorable": counts["unscorable"],
    }
    if valid:
        out["sampling/zero_std_fraction"] = counts["zero_std"] / len(valid)
        out["sampling/unique_subsets_mean"] = st.mean(r["unique"] for r in valid)
        out["sampling/one_subset"] = sum(r["unique"] == 1 for r in valid)
        out["sampling/all_wrong"] = sum(not any(r["student"]) for r in valid)
        out["sampling/all_correct"] = sum(all(r["student"]) for r in valid)
        out["sampling/mixed"] = (
            len(valid) - out["sampling/all_wrong"] - out["sampling/all_correct"]
        )
        out["sampling/unfiltered_predictor_reward"] = st.mean(
            st.mean(r["student"]) for r in valid
        )
        out["sampling/thread_only_reward"] = st.mean(r["baseline"] for r in valid)
        for category in ("scheduling", "approval", "task", "information"):
            cat = [r for r in valid if r["category"] == category]
            if cat:
                out["difficulty/" + category] = st.mean(
                    st.mean(r["student"]) for r in cat
                )
    if kept:
        out.update(
            {
                "teacher/reward": st.mean(st.mean(r["scores"]) for r in kept),
                "predictor/reward": st.mean(st.mean(r["student"]) for r in kept),
                "teacher/prefill_delta": st.mean(r["prefill"] for r in kept),
                "teacher/selected_count": st.mean(r["count"] for r in kept),
                "predictor/teacher_forced_nll": st.mean(r["nll"] for r in kept),
                "teacher/mean_group_std": st.mean(st.pstdev(r["scores"]) for r in kept),
            }
        )
    return out
