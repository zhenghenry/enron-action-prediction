"""Pack direct training candidates, keeping recovered and unaudited links distinct."""

import json
import statistics
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from glm_curate import DEST, jobs
from glm_review import read
from pairs import norm
from prepare import connect
from retrieve import subject
from screening import strip


def dump(path, rows):
    with path.open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def build():
    labels = {r["key"]: r for p in DEST.glob("*labels.jsonl") for r in read(p)}
    reviews = {r["key"]: r["review"] for r in read(DEST / "reviews.jsonl")}
    pilot = {r["id"] for r in read(Path("pilot-targets.jsonl"))}
    trial = {r["id"] for r in json.loads(Path("data/train-step/refs.json").read_text())}
    usable = []
    counts = Counter()
    for quotes in (False, True):
        for key, r, _ in jobs(quotes):
            if key not in labels:
                counts["unlabeled"] += 1
                continue
            lab = labels[key]
            if lab["status"] != "candidate":
                counts[lab["status"]] += 1
                continue
            if key not in reviews:
                counts["unreviewed"] += 1
                continue
            audit = reviews[key]
            if audit["decision"] != "pass" or audit["issue"] != "none":
                counts["review_reject"] += 1
                continue
            if r["id"] in pilot | trial:
                counts["pilot_overlap"] += 1
                continue
            if r["tier"] == 2:
                counts["metadata_only"] += 1
                continue
            usable.append((r, lab["label"], audit))
    people = sorted({r["employee"] for r, _, _ in usable})
    db = connect()
    sent = defaultdict(list)
    for (
        user,
        when,
        s,
    ) in db.execute("""select employee,date,subject from 'data/participants.parquet' join 'data/messages.parquet' using(mid)
        where kind='sender' and date < '2001-09-01' order by date""").fetchall():
        sent[user, subject(s)].append(when)
    mail = {}
    timelines = defaultdict(list)
    for mid, t, s, addr, b, participants in db.execute(
        """select mid,date,subject,sender,body,users from 'data/messages.parquet'
      join (select mid,list(distinct employee) users from 'data/participants.parquet' where employee in (select unnest(?)) group by mid) using(mid)
      where date<'2001-09-01' and date>='1996-09-01' order by date,mid""",
        [people],
    ).fetchall():
        body = strip(b[:6000])[:1500]
        if len(body) < 12:
            continue
        mail[mid] = {
            "mid": mid,
            "time": t.isoformat(),
            "sender": addr.split("@")[0],
            "subject": s or "",
            "text": body,
        }
        for user in participants:
            timelines[user].append((t, mid))
    ranks = {m: i for i, m in enumerate(mail)}
    normalized = {m: subject(d["subject"]) for m, d in mail.items()}
    seen = set()
    selected = []
    for r, label, audit in sorted(
        usable, key=lambda t: (t[0]["tier"] != 1, t[0]["split"] != "train", t[0]["id"])
    ):
        quoted = r["tier"] == "quote_only"
        user = r["employee"]
        stamp = r["quoted_wall_time"] if quoted else r["time"]
        t = datetime.fromisoformat(stamp)
        if quoted:
            t = t.replace(tzinfo=timezone.utc) - timedelta(hours=14)
            if (datetime.fromisoformat(r["reply_time"]) - t) > timedelta(days=7):
                counts["uncertain_window"] += 1
                continue
            times = sent[user, subject(r["subject"])]
            pos = bisect_left(times, t)
            if pos < len(times) and times[pos] < datetime.fromisoformat(
                r["reply_time"]
            ):
                counts["possible_earlier_reply"] += 1
                continue
        key = (user, norm(r["request"])[:140])
        if key in seen:
            counts["duplicate"] += 1
            continue
        xs = timelines[user]
        start = bisect_left(xs, (t - timedelta(days=90),))
        end = bisect_left(xs, (t,))
        title = subject(r["subject"])
        blocked = set(r.get("prior", [])) | {r["reply_id"], r.get("request_id")}
        sq = r["request"] + " " + " ".join(r.get("thread", []))
        pool = [
            ranks[mid]
            for _, mid in xs[start:end]
            if mid not in blocked
            and (not title or normalized[mid] != title)
            and mail[mid]["text"][:90] not in sq
            and r["request"][:100] not in mail[mid]["text"]
        ]
        if not pool:
            counts["empty_pool"] += 1
            continue
        seen.add(key)
        situation = {
            "recipient": user,
            "sender": r.get("sender", "unknown"),
            "timestamp": stamp,
            "subject": r["subject"],
            "incoming": r["request"],
            "earlier_thread": r.get("thread", []),
            "decision_prompt": r["request"],
        }
        assert situation["decision_prompt"] in r["request"]
        provenance = "quoted_request" if quoted else "direct"
        likely = audit["quality"] == "strong" and label["history_need"] == "likely"
        ref = {
            "id": r["id"],
            "period": r["split"],
            "provenance": provenance,
            "request_id": r.get("request_id"),
            "reply_id": r["reply_id"],
            "history_cutoff": t.isoformat(),
            "latency_seconds": r.get("latency"),
            "category": label["category"],
            "history_hypothesis": likely,
            "annotation_question": label["question"],
            "action_evidence": [a["evidence"] for a in label["actions"]],
            "actions": [
                {"type": a["type"], "details": a["details"]} for a in label["actions"]
            ],
            "reply": r["reply"],
            "verified": False,
        }
        assert all(e in ref["reply"] for e in ref["action_evidence"])
        row = {"id": r["id"], "situation": situation, "pool": pool}
        selected.append((row, ref))
    selected.sort(
        key=lambda pair: (
            pair[1]["provenance"] != "direct",
            not pair[1]["history_hypothesis"],
            pair[1]["period"] != "train",
            pair[0]["id"],
        )
    )
    counts["overflow"] = max(0, len(selected) - 3000)
    selected = selected[:3000]
    used = sorted({i for row, _ in selected for i in row["pool"]})
    lookup = {old: new for new, old in enumerate(used)}
    docs = list(mail.values())
    folder = DEST / "development"
    folder.mkdir(exist_ok=True)
    dump(folder / "mail.jsonl", (dict(docs[i], ref=lookup[i]) for i in used))
    for row, _ in selected:
        row["pool"] = [lookup[i] for i in row["pool"]]
    dump(folder / "rows.jsonl", (row for row, _ in selected))
    dump(folder / "references.jsonl", (ref for _, ref in selected))
    print(
        "labels",
        len(labels),
        "reviews",
        len(reviews),
        "selected",
        len(selected),
        counts,
        flush=True,
    )
    report = {
        "labeled": len(labels),
        "reported_usd": sum(r["cost"] or 0 for r in labels.values()),
        "status": Counter(r["status"] for r in labels.values()),
        "excluded": counts,
        "rows": len(selected),
        "median_pool": statistics.median(len(x["pool"]) for x, _ in selected),
        "by_source": Counter(r["provenance"] + "_" + r["period"] for _, r in selected),
        "by_category": Counter(r["category"] for _, r in selected),
        "history_hypotheses": sum(r["history_hypothesis"] for _, r in selected),
    }
    (DEST / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    build()
