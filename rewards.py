"""Offline replay and per-rollout rewards. Inputs come from a single student snapshot."""

import json
import math
from statistics import mean


def rewards(baseline, rollout, count, *, prefill_weight=0.5, cost=0.01, clip=0.5):
    """Return None for excluded cases. Zero context is a valid selection."""
    if baseline["mode"] != "baseline" or any(
        baseline[k] != rollout[k] for k in ("id", "target", "reply")
    ):
        raise ValueError("Expected a matched thread-only reference")
    if (
        not isinstance(count, int)
        or count < 0
        or (rollout["mode"] == "baseline" and count)
    ):
        raise ValueError("Invalid selected message count")
    if not all(math.isfinite(v) and v >= 0 for v in (cost, prefill_weight, clip)):
        raise ValueError("Invalid reward settings")
    if not all(r["judge"]["scorable"] is True for r in (baseline, rollout)):
        return None
    if len(rollout["logp"]) != len(baseline["logp"]) or not rollout["logp"]:
        raise ValueError("Reference token count mismatch")
    delta = mean(rollout["logp"]) - mean(baseline["logp"])
    if not math.isfinite(delta):
        raise ValueError("Nonfinite log probability")
    judge = rollout["judge"]
    if judge["decision"] not in ("match", "partial", "wrong") or judge[
        "details"
    ] not in ("complete", "incomplete", "contradicted", "inapplicable"):
        raise ValueError("Invalid judge verdict")
    match = int(judge["decision"] == "match" and judge["details"] != "contradicted")
    bonus = prefill_weight * max(-clip, min(clip, delta))
    return {
        "student": match,
        "generator": match + bonus - cost * count,
        "prefill_delta": delta,
        "prefill_bonus": bonus,
        "selected_count": count,
        "penalty": cost * count,
    }


def replay():
    from signal_pilot import load, modes, root

    rows = load(root / "scored.jsonl")
    base = {r["id"]: r for r in rows if r["mode"] == "baseline"}
    counts = {
        (r["id"], m): len(json.loads(r["messages"][1]["content"])["additional_history"])
        for m in modes
        for r in load(root / f"{m}.jsonl")
    }
    excluded = {r["id"] for r in rows if not r["judge"]["scorable"]}
    output = []
    for r in rows:
        k, m = r["id"], r["mode"]
        if k in excluded:
            continue
        reward = rewards(base[k], r, counts[k, m])
        output.append({"id": k, "mode": m, **reward})
    (root / "rewards.jsonl").write_text("".join(json.dumps(r) + "\n" for r in output))
    for m in modes:
        group = [r for r in output if r["mode"] == m]
        if group:
            print(
                m,
                len(group),
                {
                    k: mean(r[k] for r in group)
                    for k in ("student", "generator", "selected_count")
                },
            )
    return {(r["id"], r["mode"]): r for r in output}


if __name__ == "__main__":
    replay()
