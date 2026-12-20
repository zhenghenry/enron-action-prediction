"""Rebuild a deliberately retrospective review sample, using only training pairs."""

from pathlib import Path
import csv, json, re
from prepare import D, connect
from pairs import RE, clean
from sample import candidates
from curate import display


def excerpt(body):
    text = display(body)
    text = re.sub(r"\(\d{3}\)\s*\d{3}[-.]\d{4}", "[phone]", text)
    text = re.sub(r"\b(?:5718 Westheimer|16225 Park Ten).*?\d{5}", "[address]", text)
    for tail in [
        " Cheryl Nelson Senior Counsel",
        " Kathleen Carnahan Enron North America",
        " Paul_Puchot",
        " EB 3889",
        " Daniel Diamond",
        " Rhonda L Denton",
        " Melissa Ann Murphy",
        " Mark Confer",
        " Alan Larsen",
        " Michael Olsen@",
        " [phone]",
    ]:
        text = text.split(tail)[0]
    text = re.sub(r"\s+(?:[A-Z][a-z]+ ){0,2}\[email\]$", "", text)
    return text.strip()


def norm(sub):
    return RE.sub("", sub or "").casefold().strip()


def make():
    db = connect()
    with open("cases.tsv") as f:
        specs = list(csv.reader(f, delimiter="\t"))
    rows = {
        r["id"][:10]: r for r in candidates() if r["id"][:10] in {s[0] for s in specs}
    }
    assert len(rows) == len(specs) == len(set(r["id"] for r in rows.values()))
    db.execute("""create table matched as select p.*,memory_ids from 'data/pairs.parquet' p
     join 'data/history.parquet' using(example_id) where split='train' and tier=1""")
    db.execute(
        """create table mail as select mid,date,sender,subject,body from 'data/messages.parquet'
     where date<'2001-09-01' and left(mid,8) in (select unnest(?))""",
        [list({k for s in specs for k in s[3].split(",")})],
    )
    out = []
    for prefix, cat, kind, refs, title, before, after, label, quote, note in specs:
        x = rows[prefix]
        t, rid, aid, mem = db.execute(
            "select cutoff,request_id,reply_id,memory_ids from matched where example_id=?",
            [x["id"]],
        ).fetchone()
        earlier = []
        for k in refs.split(","):
            (mid,) = [m for m in mem if m.startswith(k)]
            mt, sender, subject, body = db.execute(
                "select date,sender,subject,body from mail where mid=?", [mid]
            ).fetchone()
            assert 0 < (t - mt).total_seconds() <= 90 * 86400 and mid not in (rid, aid)
            assert norm(subject) != norm(x["subject"]), (title, subject)
            text = excerpt(clean(body)[0])
            earlier.append(
                dict(
                    mid=mid,
                    time=mt.isoformat(),
                    sender=sender.split("@")[0],
                    subject=subject,
                    text=text[:1050] + (" …" if len(text) > 1050 else ""),
                )
            )
        req = excerpt(x["request"])
        ans = excerpt(x["reply"])
        assert quote in ans, (prefix, ans)
        out.append(
            dict(
                id=x["id"],
                request_id=rid,
                reply_id=aid,
                employee=x["user"],
                subject=x["subject"],
                split="train",
                tier=1,
                time=t.isoformat(),
                request=req,
                thread=list(map(display, x["history"])),
                memory=sorted(earlier, key=lambda m: m["time"]),
                reply=ans,
                latency=x["lag"],
                category=cat,
                kind=kind,
                title=title,
                before=before,
                after=after,
                action=label,
                evidence=quote,
                note=note,
                verified=False,
                selection="retrospective",
            )
        )
    # Never show a later case's target in an earlier case's memory.
    for i, case in enumerate(out):
        assert not {m["mid"] for m in case["memory"]} & {
            v["reply_id"] for v in out[i + 1 :]
        }
    return out


if __name__ == "__main__":
    rows = make()
    (D / "contrast.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    )
    (D / "review.html").write_text(
        Path("contrast.html.in")
        .read_text()
        .replace("__DATA__", json.dumps(rows).replace("<", "\\u003c"))
    )
