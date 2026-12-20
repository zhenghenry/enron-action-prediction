"""Validation with one selected-history arm. No additional predictor generations."""

from statistics import mean
from training.selection_metrics import summarize_choices


def summarize_history(rows):
    valid = [r for r in rows if r["status"] == "scored"]
    if not valid or not all(r["context"] for r in rows):
        raise ValueError("Invalid history validation")
    return {
        **summarize_choices([r["context"] for r in rows], "validation/selector"),
        "validation/prompts": len(rows),
        "validation/scorable": len(valid),
        "validation/predictor_reward": mean(r["rewards"][0] for r in valid),
        "validation/prefill_delta": mean(r["delta"] for r in valid),
    }


def compare_history(n, rows, history, contrast, tasks):
    valid = {r["id"]: r for r in rows if r["status"] == "scored"}
    assert valid and all(
        1 <= len(r["context"]) <= 3 and "baseline" not in r for r in rows
    )
    history[n] = valid

    def value(k):
        return valid[k]["rewards"][0]

    result = {
        "scorable": len(valid),
        "excluded": len(rows) - len(valid),
        "reward": contrast(valid, value),
        "prefill_delta": contrast(valid, lambda k: valid[k]["delta"]),
    }
    for label in ["strong", "scheduling", "information", "approval", "task"]:
        ids = [
            k
            for k in valid
            if (
                tasks[k]["strong"]
                if label == "strong"
                else tasks[k]["category"] == label
            )
        ]
        result[label] = contrast(ids, value)
    for prev in sorted({20, n - 5} | ({40} if n > 40 else set())):
        common = valid.keys() & history[prev].keys()
        result[f"rewards_change_since_{prev}"] = contrast(
            common, lambda k: value(k) - history[prev][k]["rewards"][0]
        )
    return result
