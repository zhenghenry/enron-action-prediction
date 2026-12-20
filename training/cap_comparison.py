"""Step 25 evaluation only. Share outputs for identical selected histories."""

import json, shlex, time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from training.history_policy import valid, required_prompt
from training.paired import request
from training.eval_review import paired, request as incoming
from training.reward_version import JUDGE_CONCURRENCY


def lengths(worker, texts):
    code = """import sys,json
from tokenizers import Tokenizer
t=Tokenizer.from_file('/dev/shm/enron-qwen/tokenizer.json')
print(json.dumps([len(s.ids) for s in t.encode_batch(json.load(sys.stdin),add_special_tokens=False)]))"""
    return json.loads(
        worker.run("/venv/main/bin/python -c " + shlex.quote(code), json.dumps(texts))
    )


def summarize(rows):
    scored = [r for r in rows if r["score3"] is not None and r["score8"] is not None]

    def diff(r):
        return r["score8"] - r["score3"]

    def report(rs):
        return paired([(r["employee"], diff(r)) for r in rs])

    out = dict(
        total=len(rows),
        excluded=len(rows) - len(scored),
        changed=sum(r["ids3"] != r["ids8"] for r in rows),
        over_three=sum(len(r["ids8"]) > 3 for r in rows),
        paired=report(scored),
        used_over_three=report([r for r in scored if len(r["ids8"]) > 3]),
        capped_at_three=report([r for r in scored if len(r["ids3"]) == 3]),
        strong=report([r for r in scored if r["strong"]]),
        categories={
            k: report([r for r in scored if r["category"] == k])
            for k in sorted({r["category"] for r in rows})
        },
    )
    for c in ["3", "8"]:
        out["mean_emails" + c] = mean(len(r["ids" + c]) for r in rows)
        out["mean_input_tokens" + c] = mean(r["tokens" + c] for r in rows)
        if scored:
            out["reward" + c] = mean(r["score" + c] for r in scored)
    if scored:
        out.update(
            wins=sum(diff(r) > 0 for r in scored),
            losses=sum(diff(r) < 0 for r in scored),
            net_after_email_cost=paired(
                [
                    (r["employee"], diff(r) - 0.01 * (len(r["ids8"]) - len(r["ids3"])))
                    for r in scored
                ]
            ),
        )
    return out


def run(tasks, workers, folder, baseline, verdict):
    start = time.monotonic()
    gen, pred = workers["generator"], workers["predictor"]
    if not all(w.evaluation and w.step == 25 for w in (gen, pred)):
        raise ValueError("Only step 25 evaluation may compare caps")
    out = folder / "cap-comparison"
    out.mkdir(exist_ok=True)
    base = {r["id"]: r for r in baseline}
    assert len(tasks) == len(base) and all(t["id"] in base for t in tasks)
    rows = []
    for offset in range(0, len(tasks), 32):
        block = tasks[offset : offset + 32]
        dest = out / f"block-{offset:03d}.json"
        if dest.exists():
            saved = json.loads(dest.read_text())
            assert [r["id"] for r in saved] == [t["id"] for t in block]
            rows.extend(saved)
            continue
        draws = gen.job(
            [
                dict(
                    id=t["id"],
                    messages=required_prompt(t["prompt"], 8),
                    count=len(t["candidates"]),
                    n=1,
                    history_limit=8,
                )
                for t in block
            ]
        )["result"]
        jobs = []
        chunk = []
        for t in block:
            k = t["id"]
            a = sorted(base[k]["context"])
            b = sorted(draws[k][0])
            assert valid(a, len(t["candidates"])) and valid(b, len(t["candidates"]), 8)
            y = base[k]["rewards"][0]
            r = dict(
                id=k,
                employee=incoming(t)["recipient"],
                strong=t["strong"],
                category=t["category"],
                ids3=a,
                ids8=b,
                score3=y,
                score8=y,
            )
            chunk.append(r)
            if a != b:
                jobs.append(dict(id=k, messages=request(t, b), n=1))
        predictions = pred.job(jobs)["result"] if jobs else {}

        def grade(pair):
            r, t = pair
            if r["ids3"] != r["ids8"]:
                p = predictions[r["id"]][0]
                r["prediction8"] = p
                r["score8"] = verdict(
                    t, r["ids8"], p, (out / "judge-traces.jsonl", r["id"] + "-8")
                )

        with ThreadPoolExecutor(JUDGE_CONCURRENCY) as pool:
            list(pool.map(grade, zip(chunk, block)))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(chunk))
        tmp.replace(dest)
        rows.extend(chunk)
        print("step 25 cap comparison", len(rows), flush=True)
    texts = [
        request(t, r["ids" + c])[1]["content"]
        for r, t in zip(rows, tasks)
        for c in ["3", "8"]
    ]
    counts = lengths(pred, texts)
    assert len(counts) == len(texts)
    for i, r in enumerate(rows):
        r["tokens3"], r["tokens8"] = counts[2 * i : 2 * i + 2]
    report = summarize(rows)
    report["seconds"] = time.monotonic() - start
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    metrics = {"caps/" + k: v for k, v in report.items() if isinstance(v, (float, int))}
    if report["paired"]["n"]:
        metrics["caps/reward_change"] = report["paired"]["mean"]
        metrics["caps/ci_low"], metrics["caps/ci_high"] = report["paired"][
            "employee_bootstrap_95"
        ]
    return metrics
