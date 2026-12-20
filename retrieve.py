"""Search only the recipient's previous 90 days. Never use reply text in blind ranking."""

import json
import math
import random
import re
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta

from mine import words
from pairs import RE, norm
from prepare import connect
from screening import OUT, strip

IGNORE = set(
    "enron ect corp north america houston texas email phone fax please mail would could thank regards attached attachment best forwarded original sent message subject company senior follow following tomorrow today morning good monday tuesday wednesday thursday friday information question changes look forward address team group call send help back also year week new last take first think want need like tomorrow yesterday above below response received reply email appreciate believe issues issue status meeting agreement contract draft order days comments office contact requested look understand file day month hours service services regarding questions change documents price power energy deal deals numbers number usual discussed ask put working schedule form review prior through time send than told copy going anything should other about possible still after from here available thanks next discuss check this only their seems must happy ever trying make know people any now give them soon getting wanted looks sure different following really someone thought much appreciate anything information already made going please question please letting back attached defined several".split()
)


def terms(text):
    return (
        words(
            re.sub(
                r"\b[\w.+-]+@[\w.-]+|https?://\S+|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",
                " ",
                text,
            )
        )
        - IGNORE
    )


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in IGNORE]


def subject(s):
    return norm(RE.sub("", s or ""))


def bm25(tf, df, n, size, mean):
    return (
        math.log(1 + (n - df + 0.5) / (df + 0.5))
        * tf
        * 2.2
        / (tf + 1.2 * (0.25 + 0.75 * size / max(mean, 1)))
    )


def search(query, index, n, sizes, mean):
    scores = defaultdict(float)
    for term in sorted(query):
        postings = index.get(term, {})
        if not postings or len(postings) > max(6, n * 0.35):
            continue
        bonus = 1.7 if term.isdigit() and len(term) >= 5 else 1
        for mid, tf in postings.items():
            scores[mid] += bonus * bm25(tf, len(postings), n, sizes[mid], mean)
    return scores


def corpus():
    db = connect()
    db.execute("create view mail as from 'data/messages.parquet'")
    # Build only participant-visible mail. The source dates, not archive positions, set the clock.
    by_user = defaultdict(list)
    for x in map(json.loads, (OUT / "screen.jsonl").open()):
        if not x["reason"]:
            by_user[x["employee"]].append(x)
    timeline = defaultdict(list)
    for user, mid in db.execute(
        """select distinct employee,mid from 'data/participants.parquet' join mail using(mid)
      where employee in (select unnest(?)) order by employee,mid""",
        [sorted(by_user)],
    ).fetchall():
        timeline[user].append(mid)
    docs = {}
    reader = db.execute("""select mid,date,sender,subject,body from mail where mid in
      (select mid from 'data/participants.parquet') order by date,mid""")
    while True:
        batch = reader.fetchmany(1000)
        if not batch:
            break
        for mid, t, addr, s, b in batch:
            s = s or ""
            body = strip(b[:6000])[:1500]
            if len(body) < 12 or re.search(
                r"(?i)^(?:undeliverable|auto.?reply|delivery|read:|out of office|return receipt|newsletter)",
                s,
            ):
                continue
            docs[mid] = (t, s, body, addr.split("@")[0])
    return by_user, timeline, docs


def exclusions(x, docs):
    blocked = set(x["prior"]) | {x["request_id"]}
    same = subject(x["subject"])
    sq = x["subject"] + " " + x["request"] + " " + " ".join(x["thread"][-2:])

    def valid(m):
        _, s, b, _ = docs[m]
        return (
            m not in blocked
            and (not same or same != subject(s))
            and b[:90] not in sq
            and x["request"][:100] not in b
        )

    return valid


def retrieval():
    by_user, timeline, docs = corpus()
    chosen = set()
    with (OUT / "retrieved.jsonl").open("w") as dst:
        for u, items in sorted(by_user.items()):
            history = sorted((docs[m][0], m) for m in timeline[u] if m in docs)
            index = defaultdict(dict)
            queue = deque()
            sizes = {}
            pos = 0
            for x in sorted(items, key=lambda v: v["time"]):
                t = datetime.fromisoformat(x["time"])
                start = t - timedelta(days=90)
                while pos < len(history) and history[pos][0] < t:
                    mt, m = history[pos]
                    pos += 1
                    if mt < start:
                        continue
                    _, s, b, _ = docs[m]
                    counts = Counter(tokenize((s + " ") * 2 + b[:950]))
                    queue.append((mt, m, counts))
                    sizes[m] = sum(counts.values())
                    for w, freq in counts.items():
                        index[w][m] = freq
                while queue and queue[0][0] < start:
                    _, m, counts = queue.popleft()
                    del sizes[m]
                    for w in counts:
                        del index[w][m]
                n = len(sizes)
                mean = sum(sizes.values()) / max(n, 1)
                sq = (
                    x["subject"] + " " + x["request"] + " " + " ".join(x["thread"][-2:])
                )
                a = terms(sq)
                r = search(a, index, n, sizes, mean)
                valid = exclusions(x, docs)
                # Top lexical shortlist is independent of both reply and label.
                blind = [m for m in sorted(r, key=lambda m: (-r[m], m)) if valid(m)][
                    :10
                ]
                recent = [m for _, m, _ in reversed(queue) if valid(m)]
                rng = random.Random(x["id"])
                rand = rng.sample(recent, min(3, len(recent)))
                teacher = []
                h = {}
                bq = set()
                if x["split"] in ("earlier", "train", "later"):
                    bq = terms(x["reply"][:550]) - a
                    h = search(bq, index, n, sizes, mean)

                    def score(m):
                        return math.sqrt((r[m] + 0.25) * (h[m] + 0.25))

                    teacher = [
                        m
                        for m in sorted(h, key=lambda m: (-score(m), m))
                        if r.get(m, 0) > 0 and valid(m)
                    ][:8]
                mids = sorted(set(blind + teacher + recent[:3] + rand))
                chosen.update(mids)
                overlaps = {}
                for m in mids:
                    _, sub, b, _ = docs[m]
                    w = terms(sub + " " + b)
                    overlaps[m] = [
                        round(r.get(m, 0), 3),
                        round(h.get(m, 0), 3),
                        sorted(w & a),
                        sorted(w & bq),
                    ]
                dst.write(
                    json.dumps(
                        dict(
                            id=x["id"],
                            blind=blind,
                            teacher=teacher,
                            recent=recent[:3],
                            random=rand,
                            available=len(recent),
                            signals=overlaps,
                        )
                    )
                    + "\n"
                )
    with (OUT / "memories.jsonl").open("w") as f:
        for m in sorted(chosen):
            t, s, b, who = docs[m]
            f.write(
                json.dumps(
                    dict(mid=m, time=t.isoformat(), subject=s, text=b, sender=who)
                )
                + "\n"
            )
    print(len(chosen), "distinct shortlisted messages")


if __name__ == "__main__":
    retrieval()
