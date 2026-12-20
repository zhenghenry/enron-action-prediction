"""Answer-blind 90-day candidate pools for the generator. Local IDs are per split."""

from bisect import bisect_left
from datetime import datetime, timedelta
import json, statistics, zipfile
from retrieve import corpus, exclusions
from screening import OUT
from export import read, dump, item


def pools():
    by_user, timeline, docs = corpus()
    counts = {x["id"]: x["available"] for x in read("retrieved.jsonl")}
    report = {}
    for part in ("earlier", "train", "validation", "test", "later"):
        directory = OUT / part / "generator"
        directory.mkdir(exist_ok=True)
        pool_docs = set()
        rows = []
        for employee, xs in sorted(by_user.items()):
            examples = [x for x in xs if x["split"] == part]
            if not examples:
                continue
            times = sorted((docs[m][0], m) for m in timeline[employee] if m in docs)
            for x in examples:
                t = datetime.fromisoformat(x["time"])
                left = bisect_left(times, (t - timedelta(days=90),))
                right = bisect_left(times, (t,))
                valid = exclusions(x, docs)
                mids = [m for _, m in times[left:right] if valid(m)]
                assert len(mids) == counts[x["id"]] and not set(mids).intersection(
                    x["prior"] + [x["reply_id"], x["request_id"]]
                )
                pool_docs.update(mids)
                rows.append((x, mids))
        lookup = {mid: i for i, mid in enumerate(sorted(pool_docs))}
        with (directory / "mail.jsonl").open("w") as f:
            for m, i in lookup.items():
                t, s, b, sender = docs[m]
                dump(
                    f,
                    dict(
                        mid=m,
                        ref=i,
                        time=t.isoformat(),
                        subject=s,
                        sender=sender,
                        text=b,
                    ),
                )
        with (directory / "rows.jsonl").open("w") as f:
            for x, mids in sorted(rows, key=lambda r: r[0]["id"]):
                sit = json.loads(item(x, [])["messages"][1]["content"])
                del sit["additional_history"]
                dump(f, dict(id=x["id"], situation=sit, pool=[lookup[m] for m in mids]))
        sizes = [len(ms) for _, ms in rows]
        report[part] = dict(
            rows=len(rows),
            median=statistics.median(sizes),
            maximum=max(sizes),
            empty=sizes.count(0),
        )
    (OUT / "pools.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    with zipfile.ZipFile(
        OUT / "generator-inputs.zip",
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=3,
    ) as z:
        for part in ("earlier", "train", "validation"):
            for name in ("mail.jsonl", "rows.jsonl"):
                z.write(OUT / part / "generator" / name, part + "/" + name)
        z.write("select_context.py")


if __name__ == "__main__":
    pools()
