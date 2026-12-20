"""Rejudge fixed pilot predictions with the exact predictor context."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from rewards import rewards
from signal_pilot import judge, load, modes, root


def main():
    gen = root / "generator"
    rows = load(root / "scored.jsonl") + load(gen / "evaluated.jsonl")
    thinking = "--thinking" in sys.argv
    if thinking:
        preds = {
            (r["id"], r["mode"]): r for r in load(root / "thinking/predictions.jsonl")
        }
        assert len(preds) == len(rows)
        for row in rows:
            result = preds[row["id"], row["mode"]]
            if not result["actions"] or not (
                result["usage"].get("thinking_enabled")
                or result["usage"].get("thinking_tokens")
            ):
                raise ValueError("Missing final answer or reasoning")
            row["prediction"] = result["actions"]
            row["usage"] = result["usage"]
    inputs = {
        (r["id"], m): json.loads(r["messages"][1]["content"])
        for m in modes + ["generator"]
        for r in load((gen if m == "generator" else root) / f"{m}.jsonl")
    }

    def score(r):
        context = inputs[r["id"], r["mode"]]
        assert "additional_history" in context
        j, grade = judge(context, r["reply"], r["prediction"])
        return dict(r, judge=j, score=grade, previous_judge=r["judge"])

    with ThreadPoolExecutor(16) as pool:
        updated = list(pool.map(score, rows))
    base = {r["id"]: r for r in updated if r["mode"] == "baseline"}
    for r in updated:
        k = r["id"]
        count = len(inputs[k, r["mode"]]["additional_history"])
        r["reward"] = rewards(base[k], r, count)
    ((root / "thinking" if thinking else root) / "context-judgments.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in updated)
    )


if __name__ == "__main__":
    main()
