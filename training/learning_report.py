"""Compare earliest and latest scores per repeated situation in complete collections."""

import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def report(root):
    by_prompt = defaultdict(list)
    table = []
    for f in sorted(root.glob("step-*/metrics.json")):
        m = json.loads(f.read_text())
        for r in map(json.loads, (f.parent / "rows.jsonl").open()):
            vals = [v for v in r.get("rewards", []) if v is not None]
            if vals:
                by_prompt[r["id"]].append((tuple(r["context"]), mean(vals)))
        table.append(
            {
                k: m[k]
                for k in (
                    "train/optimizer_step",
                    "predictor/loss",
                    "sampling/unfiltered_predictor_reward",
                    "predictor/reward",
                    "predictor/reference_kl_fixed_routes",
                    "predictor/mismatch/sampler_to_trainer_kl_on_support",
                )
            }
        )

    def compare(same):
        pairs = [
            (xs[0][1], xs[-1][1])
            for xs in by_prompt.values()
            if len(xs) > 1 and (not same or xs[0][0] == xs[-1][0])
        ]
        if not pairs:
            return None
        diffs = [b - a for a, b in pairs]
        rng = random.Random(0)
        samples = sorted(
            sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000)
        )
        return dict(
            prompts=len(pairs),
            early=mean(x for x, y in pairs),
            late=mean(y for x, y in pairs),
            change=mean(diffs),
            improved=sum(z > 0 for z in diffs),
            declined=sum(z < 0 for z in diffs),
            bootstrap_95=[samples[250], samples[9749]],
        )

    return dict(
        completed=table, all_repeated=compare(False), fixed_selection=compare(True)
    )


if __name__ == "__main__":
    d = Path("data/paired")
    data = report(d)
    print(data["all_repeated"], data["fixed_selection"])
    (d / "learning.json").write_text(json.dumps(data, indent=2))
