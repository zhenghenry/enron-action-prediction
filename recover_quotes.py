"""Find quoted requests missing as standalone messages. Audit-only until chronology and linkage pass."""

import json
import re
from collections import Counter
from datetime import datetime
from hashlib import sha256

from pairs import QUOTE, RE, clean, norm, split
from prepare import connect
from screening import ASK, AUTO, OUT, rows, strip


def parse(employee, t, sub, body):
    marker = QUOTE.search(body)
    if not marker or "forwarded" in marker[0].lower():
        return
    chunk = body[marker.start() :]
    subject = re.search(
        r"(?im)^[ \t]*subject:[ \t]*(.*?)(?:\n[ \t]*\n)",
        chunk[:2600],
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    if not subject:
        return
    title = " ".join(subject[1].split())
    if norm(RE.sub("", title)) != norm(RE.sub("", sub)):
        return
    header = chunk[: subject.start()]
    to = re.search(r"(?ims)^[ \t]*to:(.*?)(?=\n[ \t]*(?:cc|bcc):|\Z)", header)
    if not to or not re.search(
        r"\b" + re.escape(employee.split("-")[0]) + r"\b", to[1], re.IGNORECASE
    ):
        return
    sender = "unknown"
    before = body[: marker.start()].strip()
    stamp = re.search(
        r"(\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s+[AP]M)", header, re.IGNORECASE
    )
    if stamp:
        fmt = (
            "%m/%d/%Y %I:%M %p"
            if len(stamp[1].split()[0].split("/")[-1]) == 4
            else "%m/%d/%y %I:%M %p"
        )
        if not header[: stamp.start()].strip():
            if "\n" not in before:
                return
            before, sender = before.rsplit("\n", 1)
    else:
        stamp = re.search(
            r"(?im)^\s*sent:\s*(?:[a-z]+, )?([a-z]+ \d{1,2}, \d{4} \d{1,2}:\d{2} [ap]m)",
            header,
        )
        fmt = "%B %d, %Y %I:%M %p"
    if not stamp:
        return
    try:
        dt = datetime.strptime(stamp[1], fmt)
    except ValueError:
        return
    # Wall time is only a screening heuristic. Never export it as a verified receipt timestamp.
    lag = (t.replace(tzinfo=None) - dt).total_seconds()
    if not 0 < lag <= 604800 or split(dt, True) != split(t, True):
        return
    req = strip(chunk[subject.end() :])
    reply = strip(before)
    if (
        not 12 <= len(req) <= 2600
        or not 2 <= len(reply) <= 2000
        or AUTO.match(reply)
        or AUTO.match(req)
    ):
        return
    from_line = re.search(r"(?im)^\s*From:\s*([^\n]+)", header)
    if from_line:
        sender = from_line[1].split(" on ")[0]
    sender = (
        sender.strip().split("/")[0].split("<")[0].split("@")[0].strip()[:90]
        or "unknown"
    )
    _, prev = clean(chunk[subject.end() :])
    thread = [strip(prev)[:1200]] if prev and strip(prev) else []
    return title, req, reply, dt.isoformat(), sender, thread


def recovered():
    known = {
        (r["employee"], norm(r["request"])[:140])
        for r in rows()
        if r["split"] in ("earlier", "train")
    }
    db = connect()
    result = db.execute("""select employee,date,mid,subject,body from 'data/messages.parquet' join 'data/participants.parquet' using(mid)
    where kind='sender' and date>='1997-01-01' and date<'2001-09-01' and lower(trim(subject)) like 're:%'
    and mid not in (select reply_id from 'data/archive/pairs.parquet') order by date,mid""")
    for employee, t, mid, s, b in result.fetchall():
        parsed = parse(employee, t, s, b)
        if not parsed:
            continue
        title, req, reply, stamp, sender, thread = parsed
        key = employee, norm(req)[:140]
        if key in known:
            continue
        known.add(key)
        yield {
            "id": sha256(("quote:" + mid).encode()).hexdigest(),
            "employee": employee,
            "split": split(t, True),
            "tier": "quote_only",
            "reply_id": mid,
            "subject": title,
            "request": req,
            "reply": reply,
            "quoted_wall_time": stamp,
            "sender": sender,
            "thread": thread,
            "reply_time": t.isoformat(),
            "cue": bool(ASK.search(req)),
            "verified": False,
        }


if __name__ == "__main__":
    counts = Counter()
    (OUT / "glm").mkdir(exist_ok=True)
    with (OUT / "glm/quotes.tmp").open("w") as f:
        for r in recovered():
            print(json.dumps(r), file=f)
            counts[r["split"], r["cue"]] += 1
    (OUT / "glm/quotes.tmp").replace(OUT / "glm/quotes.jsonl")
    print(counts)
