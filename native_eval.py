"""Recompute fixed-target evidence scores and independently judge final answers."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median

from rewards import rewards
from signal_pilot import judge, load, modes, post, prefill, root


def main():
    assert root.name == "native"
    dest = root / "thinking"
    refs = {r["id"]: r for r in load(root / "scored.jsonl") if r["mode"] == "baseline"}
    prompts = {
        (r["id"], m): r["messages"]
        for m in [*modes, "generator"]
        for r in load((root / "generator" if m == "generator" else root) / f"{m}.jsonl")
        if r["id"] in refs
    }
    assert len(prompts) == 80
    path = dest / "prefill.jsonl"
    if "--prefill" in sys.argv:

        def fixed(key):
            k, m = key
            target = refs[k]["target"]
            lp = prefill(prompts[key], target)
            tokens = post(
                "tokenize",
                prompt=target,
                add_special_tokens=False,
                return_token_strs=True,
            )["token_strs"]
            start = tokens.index('"type') + 3
            end = tokens.index('",', start)
            assert len(lp) == len(tokens)
            return {
                "id": k,
                "mode": m,
                "target": target,
                "reply": refs[k]["reply"],
                "logp": lp,
                "mean": mean(lp),
                "total": sum(lp),
                "action_lp": sum(lp[start:end]),
            }

        with ThreadPoolExecutor(8) as workers:
            rows = list(workers.map(fixed, prompts))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return
    preds = {
        (r["id"], r["mode"]): r
        for f in ("predictions", "generator-only")
        for r in load(dest / (f + ".jsonl"))
    }
    assert set(preds) == set(prompts)

    def score(row):
        key = row["id"], row["mode"]
        prediction = preds[key]
        assert prediction["usage"]["thinking_enabled"] and prediction["actions"]
        context = json.loads(prompts[key][1]["content"])
        j, grade = judge(context, row["reply"], prediction["actions"])
        return dict(
            row,
            judge=j,
            score=grade,
            prediction=prediction["actions"],
            usage=prediction["usage"],
            count=len(context["additional_history"]),
        )

    with ThreadPoolExecutor(8) as workers:
        rows = list(workers.map(score, load(path)))
    base = {r["id"]: r for r in rows if r["mode"] == "baseline"}
    for row in rows:
        row["reward"] = rewards(base[row["id"]], row, row["count"])
    (dest / ("h200.jsonl" if "--h200" in sys.argv else "context-judgments.jsonl")).write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    skip = {r["id"] for r in rows if r["reward"] is None}
    for m in [*modes, "generator"]:
        group = [r for r in rows if r["mode"] == m and r["id"] not in skip]
        print(
            m,
            len(group),
            sum(r["reward"]["student"] for r in group),
            mean(r["reward"]["generator"] for r in group),
            median(r["reward"]["prefill_delta"] for r in group),
        )


if __name__ == "__main__":
    main()
