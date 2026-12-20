"""Report only completed samples and optimizer metrics. No email text."""

import json
from pathlib import Path
from statistics import mean
from training.batch_score import summarize


def report(root):
    metrics = []
    rows = []
    out = {}
    for d in sorted(root.glob("step-??")):
        records = d / "prompts.jsonl"
        if not records.exists():
            continue
        samples = [json.loads(line) for line in records.open() if line.endswith("\n")]
        if not (d / "metrics.json").exists():
            out["in_progress"] = dict(step=d.name, **summarize(samples))
            rows += samples
            continue
        step = json.loads((d / "metrics.json").read_text())
        assert step["train/trajectories"] == 8192 and step["sampling/retained"] == 256
        metrics.append(step)
        rows += samples
    out["completed_steps"] = len(metrics)
    valid = [r for r in rows if "scores" in r]
    if valid:
        out["sampled_prompts"] = len(rows)
        out["scorable_prompts"] = len(valid)
        out["zero_std_prompts"] = sum(r["status"] == "zero_std" for r in valid)
        out["single_selection_set"] = sum(r["unique"] == 1 for r in valid)
        for subset, selected in [
            ("all", valid),
            ("different_selections", [r for r in valid if r["unique"] > 1]),
            ("history_likely", [r for r in valid if r["strong"]]),
            ("direct", [r for r in valid if r["source"] == "direct"]),
        ]:
            if selected:
                out[subset] = dict(
                    n=len(selected),
                    all_wrong=sum(not any(r["student"]) for r in selected),
                    all_right=sum(all(r["student"]) for r in selected),
                    mixed=sum(min(r["student"]) != max(r["student"]) for r in selected),
                    predictor_reward=mean(mean(r["student"]) for r in selected),
                    baseline=mean(r["baseline"] for r in selected),
                )
    for k in (
        "teacher/reference_kl_fixed_routes",
        "mismatch/sampler_to_trainer_kl_on_support",
        "mismatch/mean_abs_logprob",
        "teacher/loss",
        "predictor/reward",
    ):
        if metrics:
            x = [step[k] for step in metrics]
            out[k] = dict(
                first=x[0],
                last=x[-1],
                minimum=min(x),
                maximum=max(x),
                mean=mean(x),
                nonzero_steps=sum(a != 0 for a in x),
            )
            if len(x) >= 6:
                out[k].update(first_three=mean(x[:3]), last_three=mean(x[-3:]))
    return out


if __name__ == "__main__":
    root = Path("data/dynamic-high")
    data = json.dumps(report(root), indent=2, allow_nan=False)
    (root / "diagnostics.json").write_text(data)
    print(data)
