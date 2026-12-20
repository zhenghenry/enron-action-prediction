import json
import re

from pairs import clean
from prepare import D, connect


def candidates(split="train", tier=1):
    db = connect()
    db.execute("create view mail as from 'data/messages.parquet'")
    rows = db.execute(
        """select e.example_id,r.subject,r.body,a.body,e.prior,p.latency,e.employee
    from 'data/examples.parquet' e join 'data/pairs.parquet' p using(example_id)
    join mail r on r.mid=e.request_id join mail a on a.mid=p.reply_id
    where e.split=? and p.tier=? order by e.example_id""",
        [split, tier],
    ).fetchall()
    past = {
        k: clean(v)[0]
        for k, v in db.execute(
            """select mid,body from mail where mid in
    (select unnest(prior) from 'data/examples.parquet' where split=?)""",
            [split],
        ).fetchall()
    }
    for key, sub, req, ans, prior, lag, user in rows:
        yield dict(
            id=key,
            subject=sub,
            request=clean(req)[0],
            history=[past[k] for k in prior],
            reply=clean(ans)[0],
            lag=lag,
            user=user,
        )


def pool():
    chosen = []
    for x in candidates():
        s = x["request"]
        if (
            15 <= len(s) <= 310
            and s.count("?") == 1
            and not x["history"]
            and not re.search("(?i)^(re|fw):", x["subject"] or "")
        ):
            chosen.append(x)
    return chosen


if __name__ == "__main__":
    chosen = pool()
    print(len(chosen))
    (D / "pool.json").write_text(json.dumps(chosen))
    for i, x in enumerate(chosen[:22]):
        print(i, x["request"][:135].replace("\n", " "))
