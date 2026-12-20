from sample import candidates
from prepare import connect, D
from pairs import clean, RE
import json, re, math, collections


def flat(s):
    return " ".join((s or "").split())


def norm(s):
    return RE.sub("", flat(s)).lower()


def words(s):
    return set(re.findall(r"[a-z0-9]{3,}", s.lower())) - set(
        "thanks enron com corp america north attached original message mail subject fax phone email please will would have from been this that about think should could which know let time for don not can are you the and but she his her today right get had just these all with any may what one our there was your how here more very also their they like still want some only need see work good best than day did out when new sent before after other into much".split()
    )


def mine():
    db = connect()
    pool = {}
    freq = collections.Counter()
    for mid, t, subject, body, sender in db.execute(
        """select mid,date,subject,body,sender from 'data/messages.parquet' where date>='2000-09-02' and date<'2001-09-01' order by mid"""
    ).fetchall():
        s = flat(clean(body)[0])[:3000]
        if len(s) < 15:
            continue
        w = words(s[:1500] + " " + flat(subject))
        freq.update(w)
        pool[mid] = (t.isoformat(), subject, s, sender, w)
    weights = {k: math.log(110000 / (20 + v)) ** 1.65 for k, v in freq.items()}
    data = list(candidates())
    rows = db.execute(
        """select p.example_id,cutoff,request_id,reply_id,memory_ids from 'data/pairs.parquet' p join 'data/history.parquet' using(example_id) where split='train' and tier=1 order by example_id"""
    ).fetchall()
    with open("data/mined.jsonl", "w") as f:
        for i, (x, r) in enumerate(zip(data, rows)):
            key, t, req, rep, mids = r
            assert key == x["id"]
            a, b = flat(x["request"]), flat(x["reply"])
            wa = words(a[:650] + " " + flat(x["subject"]))
            wb = words(b[:430].split("Enron North")[0]) - wa
            results = []
            for mid in mids:
                if mid not in pool:
                    continue
                mt, sub, s, sender, w = pool[mid]
                if norm(x["subject"]) == norm(sub) or s[:60] in a or s[:60] in b:
                    continue
                ma = wa & w
                mb = wb & w
                sa = sum(weights[u] for u in ma)
                sb = sum(weights[u] for u in mb)
                if sa + sb < 12:
                    continue
                results.append(
                    (
                        round(
                            (sa + 8) ** 0.5 * (sb + 3) ** 0.75 / (1 + len(s) / 2800), 1
                        ),
                        mid,
                        sorted(ma),
                        sorted(mb),
                    )
                )
            h = []
            for sc, mid, ma, mb in sorted(results, reverse=True)[:8]:
                mt, sub, s, sender, _ = pool[mid]
                h.append(
                    dict(
                        mid=mid,
                        time=mt,
                        sub=sub,
                        body=s,
                        sender=sender,
                        score=sc,
                        ma=ma,
                        mb=mb,
                    )
                )
            f.write(
                json.dumps(dict(**x, i=i, t=t.isoformat(), req=req, rep=rep, h=h))
                + "\n"
            )


if __name__ == "__main__":
    mine()
