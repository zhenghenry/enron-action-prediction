"""Two passes, fail closed on unsupported labels. Split-specific JSONL resumes via model cache."""

import argparse
import json

from model import ACTIONS, CATEGORIES, MODEL, STR, enum, inputs, obj, run
from prepare import D, connect
from sample import candidates


def annotate(x):
    base = inputs(x)
    label = run(
        "Classify only the new request to the recipient. Choose one category: "
        + ", ".join(CATEGORIES)
        + ". Use SKIP for multiple independent requests, automation, ambiguity, or no request. "
        "Copy a short exact quote from request as evidence, empty for SKIP.",
        base,
        obj(category=enum(CATEGORIES + ["SKIP"]), quote=STR),
    )
    if label["category"] == "SKIP":
        return dict(status="excluded")
    if (
        label["category"] not in CATEGORIES
        or not label["quote"].strip()
        or label["quote"] not in x["request"]
    ):
        return dict(status="review_request")
    answer = run(
        "Extract intentional actions expressed in the new reply only. "
        "Return each type, explicit details, and an exact verbatim evidence substring from reply. "
        "No inferred motives. Return empty actions for automated or unclear replies. Types: "
        + ", ".join(ACTIONS),
        dict(**base, category=label["category"], reply=x["reply"]),
        obj(
            actions=dict(
                type="array", items=obj(type=enum(ACTIONS), details=STR, evidence=STR)
            )
        ),
    )
    actions = answer["actions"]
    ok = actions and all(
        a["type"] in ACTIONS and a["evidence"].strip() and a["evidence"] in x["reply"]
        for a in actions
    )
    return dict(status="accepted" if ok else "review_reply", **label, **answer)


def generate(split, tiers, limit):
    dest = D / f"labels-{split}.jsonl"
    done = {json.loads(line)["id"] for line in dest.open()} if dest.exists() else set()
    n = 0
    with dest.open("a") as f:
        for tier in tiers:
            for x in candidates(split, tier):
                if x["id"] in done:
                    continue
                if limit and n >= limit:
                    break
                try:
                    result = annotate(x)
                except (ValueError, KeyError) as exc:
                    result = dict(status="review_format", error=str(exc))
                f.write(
                    json.dumps(dict(id=x["id"], tier=tier, model=MODEL, **result))
                    + "\n"
                )
                f.flush()
                n += 1
                print(split, n, result["status"], flush=True)
    if dest.stat().st_size:
        connect().execute(
            f"copy (from read_json_auto('{dest}',sample_size=-1)) to 'data/labels-{split}.parquet'"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="train"
    )
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--include-validated-tier2", action="store_true")
    args = parser.parse_args()
    generate(args.split, [1, 2] if args.include_validated_tier2 else [1], args.limit)
