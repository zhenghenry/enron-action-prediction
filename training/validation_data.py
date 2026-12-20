"""Freeze direct September and October pairs before any optimizer updates."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import glm_curate as glm
from glm_review import review, read
from screening import rows, reject
from training.batch_data import build, out
from hashlib import sha256


def main():
    assert glm.EFFORT == "high"
    glm.KEY = glm.api_key()
    val = Path("data/archive/validation")
    existing = {r["id"]: r for r in read(val / "references.jsonl")}
    train = read(Path("data/archive/glm-high/development/references.jsonl"))
    blocked = {r[key] for r in train for key in ["id", "request_id", "reply_id"]}
    source = {}
    for r in rows():
        if r["split"] != "validation" or reject(r) or r["id"] not in existing:
            continue
        assert "2001-09" <= r["time"] < "2001-11" and r["tier"] == 1
        if blocked.intersection([r["request_id"], r["reply_id"], r["id"], *r["prior"]]):
            continue
        body = {k: glm.scrub(r[k]) for k in ("subject", "request", "reply")}
        source[r["id"]] = (r["id"], r, body)

    def run(path, work, fn, n):
        seen = {x["key"]: x for x in read(path)}
        with path.open("a") as f, ThreadPoolExecutor(n) as pool:
            for x in pool.map(fn, [v for k, v in work.items() if k not in seen]):
                if x:
                    print(json.dumps(x), file=f, flush=True)
                    seen[x["key"]] = x
        return seen

    labels = run(out / "validation-labels.jsonl", source, glm.annotate, 48)
    print(len(source), len(labels), sum(x["cost"] for x in labels.values()), flush=True)
    proposals = {
        k: (k, dict(source[k][2], proposed_label=v["label"]))
        for k, v in labels.items()
        if v["status"] == "candidate"
    }
    checked = run(out / "validation-reviews.jsonl", proposals, review, 10)
    refs = {}
    for k, x in checked.items():
        j = x["review"]
        if j["decision"] != "pass" or j["issue"] != "none":
            continue
        label = labels[k]["label"]
        refs[k] = dict(
            id=k,
            period="validation",
            provenance="direct",
            history_hypothesis=(
                label["history_need"] == "likely" and j["quality"] == "strong"
            ),
            category=label["category"],
            reply=source[k][1]["reply"],
            actions=[
                dict(type=a["type"], details=a["details"]) for a in label["actions"]
            ],
        )
    build(val / "generator", refs, "validation")
    path = out / "validation.json"
    print(len(refs), sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
