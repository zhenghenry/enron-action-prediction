"""Paired quality checks on the same raw requests and observed replies."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read(d):
    labels = {
        x["key"]: x for p in d.glob("*labels.jsonl") for x in map(json.loads, p.open())
    }
    assert len(labels) == 10215
    review = {
        x["key"]: x["review"] for x in map(json.loads, (d / "reviews.jsonl").open())
    }
    blind = {x["key"]: x["review"] for x in map(json.loads, (d / "blind.jsonl").open())}
    assert not set(review) & set(blind) and set(review) | set(blind) == set(labels)
    passed = lambda v: v["decision"] == "pass" and v["issue"] == "none"
    records = {}
    for k, x in labels.items():
        assert (x["status"] == "candidate") == (k in review)
        records[x["id"]] = dict(
            candidate=k in review,
            accepted=k in review and passed(review[k]),
            miss=k in blind and passed(blind[k]),
            status=x["status"],
            issue=review[k]["issue"] if k in review else None,
            reasoning=x.get("reasoning_tokens"),
            cost=x["cost"],
        )
    return records


def compare():
    root = Path("data/archive")
    low, high = map(read, [root / "glm", root / "glm-high"])
    assert low.keys() == high.keys() and len(high) == 10215
    assert all(v["reasoning"] > 0 for v in high.values())
    out = {"mean_high_reasoning_tokens": mean(v["reasoning"] for v in high.values())}
    for name, d in [("low", low), ("high", high)]:
        counts = Counter()
        for v in d.values():
            counts["proposals"] += v["candidate"]
            counts["accepted"] += v["accepted"]
            counts["possible_misses"] += v["miss"]
            counts["bad_spans"] += v["status"] in ["question_span", "reply_span"]
            counts["wrong_action"] += v["issue"] == "wrong_action"
        out[name] = dict(
            counts,
            pass_fraction=counts["accepted"] / counts["proposals"],
            reported_cost=sum(v["cost"] for v in d.values()),
        )
    out["paired"] = Counter(
        "both" if a and b else "low_only" if a else "high_only" if b else "neither"
        for a, b in ((low[k]["accepted"], high[k]["accepted"]) for k in high)
    )
    print(out)
    (root / "glm-high" / "comparison.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    compare()
