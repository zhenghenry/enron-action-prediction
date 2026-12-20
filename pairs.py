import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import timedelta

from prepare import D, connect

QUOTE = re.compile(
    r"(?im)^[ \t]*(?:-{2,}\s*(?:original message|forwarded by)|>{1,2}\s|on .{4,160}wrote:|from:\s*[^\n]+\n\s*(?:sent|date):|[^\n]{0,90}\d\d?/\d\d?/\d{2,4}\s+\d+:\d+\s*(?:am|pm)\s*\n\s*to:)"
)
RE = re.compile(r"^(?:\s*re\s*:\s*)+", re.IGNORECASE)
AUTO = re.compile(
    r"^(?:out of office|automatic reply|undeliverable|delivery status|auto.?reply|returned mail)",
    re.IGNORECASE,
)
GENERIC = {
    "update",
    "meeting",
    "hello",
    "question",
    "hi",
    "thanks",
    "test",
    "report",
    "schedule",
    "follow up",
    "status",
    "fyi",
}
WEEK = 7 * 86400


def clean(body):
    a = QUOTE.split(body or "", 1)
    return a[0].strip(), QUOTE.split(
        a[1].lstrip("\n\r ").split("\nSubject:", 1)[-1], 1
    )[0].strip() if len(a) > 1 else ""


def norm(t):
    return re.sub("[^a-z0-9]+", "", t.lower())


def split(t, full=False):
    s = str(t)[:10]
    if "2000-12-01" <= s < "2001-09-01":
        return "train"
    if "2001-09-01" <= s < "2001-11-01":
        return "validation"
    if "2001-11-01" <= s < "2001-12-01":
        return "test"
    if full:
        if "1997-01-01" <= s < "2000-12-01":
            return "earlier"
        if "2001-12-01" <= s < "2003-01-01":
            return "later"
        return "date_review"
    return ""


def allowed(t, r, full=False):
    part = split(t, full)
    return bool(
        part
        and 0 < (r - t).total_seconds() <= WEEK
        and (part == "test" or split(r, full) == part)
    )


def tier(candidates, quote, sub, reply):
    # Candidates are all messages from the counterparty in the preceding week.
    quoted = norm(quote)
    hits = [
        mid
        for mid, s, fragment in candidates
        if len(fragment) >= 26 and fragment in quoted
    ]
    if len(hits) == 1:
        return hits[0], 1
    same = [m for m, s, _ in candidates if s == sub]
    if not quote and reply and len(same) == 1 and len(sub) >= 6 and sub not in GENERIC:
        return same[0], 2
    return None, 0


def build(full=False):
    dest = D / "archive" if full else D
    dest.mkdir(exist_ok=True)
    db = connect()
    q = db.execute
    ids = dict(
        q("select sender,box from 'data/identities.parquet' where trusted").fetchall()
    )

    def who(x):
        return ids.get(x.strip().lower(), x.strip().lower())

    rows = q(f"""
    with dest as (select mid,list_distinct(flatten(list("to"))) recipients from 'data/copies.parquet' group by mid)
    select mid,date,sender,recipients,subject,body from 'data/messages.parquet' join dest using(mid)
    where {"date is not null" if full else "date >= '2000-09-02' and date<'2001-12-08'"} order by date,mid
    """)
    directed = defaultdict(list)
    meta, parents, possible, ambiguous = {}, {}, defaultdict(list), {}
    counts = Counter()
    while True:
        batch = rows.fetchmany(1000)
        if not batch:
            break
        for mid, t, addr, recips, subject, body in batch:
            subj = (subject or "").strip()
            author = who(addr)
            to = {who(x) for x in recips if x and x.strip()} - {author}
            if not author or not to or len(to) > 10 or AUTO.search(subj):
                continue
            text, quote = clean(body)
            if not text or re.match(r"(?i)^(?:fw|fwd):", subj):
                continue
            sub = " ".join(RE.sub("", subj).lower().split())
            meta[mid] = (t, author, sub)
            candidates = []
            for other in sorted(to):
                for old in reversed(directed[other, author]):
                    dt = (t - meta[old[0]][0]).total_seconds()
                    if dt > WEEK:
                        break
                    if dt > 0:
                        candidates.append(old)
            parent, level = tier(candidates, quote, sub, RE.match(subj))
            if parent:
                parents[mid] = parent
                if author in ids.values() and split(meta[parent][0], full):
                    possible[parent, author].append((mid, level))
            elif RE.match(subj) or quote:
                for old, s, _ in candidates:
                    if s == sub:
                        ambiguous.setdefault((old, author), t)
            snippet = norm(text[:400])[:100]
            for other in to:
                directed[author, other].append((mid, sub, snippet))
    output = []
    tag = {}
    for (req, u), options in sorted(possible.items(), key=lambda x: meta[x[0][0]][0]):
        resp, level = options[0]
        t, sender, sub = meta[req]
        end = meta[resp][0]
        if ambiguous.get((req, u), end + timedelta(seconds=1)) <= end or (
            len(options) > 1 and meta[options[1][0]][0] == end
        ):
            counts["ambiguous_first"] += 1
            continue
        if not allowed(t, end, full):
            counts["boundary"] += 1
            continue
        thread = []
        p = req
        while p in parents:
            p = parents[p]
            thread.append(p)
        root = p
        part = split(t, full)
        if tag.setdefault(root, part) != part:
            counts["thread_crossing"] += 1
            continue
        key = hashlib.sha256((req + u).encode()).hexdigest()
        output.append(
            dict(
                example_id=key,
                employee=u,
                request_id=req,
                reply_id=resp,
                cutoff=t.isoformat(),
                thread_id=root,
                prior=thread[::-1],
                split=part,
                tier=level,
                latency=int((end - t).total_seconds()),
            )
        )
    with (dest / "pairs.jsonl").open("w") as file:
        for item in output:
            file.write(json.dumps(item) + "\n")
    q(
        """copy (select * replace(cutoff::timestamptz as cutoff) from read_json_auto('data/pairs.jsonl',sample_size=-1,columns={
    example_id:'VARCHAR',employee:'VARCHAR',request_id:'VARCHAR',reply_id:'VARCHAR',cutoff:'VARCHAR',thread_id:'VARCHAR',
    prior:'VARCHAR[]',split:'VARCHAR',tier:'INTEGER',latency:'INTEGER'})) to 'data/pairs.parquet';
    copy (with visible as (select distinct employee,mid from 'data/participants.parquet')
    select example_id,employee,request_id,cutoff,split,coalesce((select list(mid order by ord) from unnest(prior) with ordinality x(mid,ord)
    join visible v using(mid) where v.employee=p.employee),[]::varchar[]) as prior
    from 'data/pairs.parquet' p) to 'data/examples.parquet';""".replace(
            "data/pairs.", f"{dest}/pairs."
        ).replace("data/examples.", f"{dest}/examples.")
    )
    counts["yield_by_split"] = q(
        f"select split,tier,count(*),count(distinct employee),countif(latency<=86400),countif(latency<=259200) from '{dest}/pairs.parquet' group by all order by all"
    ).fetchall()
    print(counts)
    (dest / "pair_stats.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    build()
