"""Read-only aggregate checks, without inspecting held-out mail."""

import json

from prepare import D, connect


def verify():
    db = connect()
    for name in ["pairs", "messages", "examples", "participants"]:
        db.execute(f"create view {name} as from 'data/{name}.parquet'")
    checks = {
        "duplicate_examples": "select example_id from pairs group by 1 having count(*)>1",
        "duplicate_requests": "select employee,request_id from pairs group by all having count(*)>1",
        "split_overlap": "select thread_id from pairs group by 1 having count(distinct split)>1",
        "bad_target": """select * from pairs p join messages m on p.reply_id=m.mid where
        epoch(m.date-p.cutoff)<>latency or latency<=0 or latency>604800 or
        (split='train' and m.date>='2001-09-01') or (split='validation' and m.date>='2001-11-01')""",
        "wrong_user": """select example_id from pairs p where not exists (
      select 1 from participants a where a.mid=p.request_id and a.employee=p.employee and a.kind='to')
      or not exists(select 1 from participants a where a.mid=p.reply_id and a.employee=p.employee and a.kind='sender')""",
        "invisible_or_future": """select * from (select unnest(prior) mid,employee,cutoff from examples) e join messages m using(mid)
       where m.date>=e.cutoff or not exists(select 1 from participants a where a.mid=e.mid and a.employee=e.employee)""",
    }
    violations = {
        name: db.execute("select count(*) from (" + sql + ")").fetchone()[0]
        for name, sql in checks.items()
    }
    print(violations)
    if any(violations.values()):
        raise ValueError("failed integrity checks")
    # Calculate the searchable memory pool without loading message bodies.
    db.execute("""copy (with mail as (select distinct p.employee,m.mid,m.date from participants p join messages m using(mid))
    select e.example_id, list(m.mid order by m.date,m.mid) filter(where m.mid is not null) as memory_ids
    from examples e left join mail m on m.employee=e.employee and m.date<e.cutoff
    and m.date>=e.cutoff-interval '90 days' and not list_contains(e.prior,m.mid)
    group by e.example_id) to 'data/history.parquet'""")
    coverage = db.execute("""select split,count(*),countif(len(prior)>0),median(coalesce(len(memory_ids),0)),countif(memory_ids is null)
      from 'data/history.parquet' join examples using(example_id) group by 1 order by 1""").fetchall()
    print(coverage)
    (D / "verification.json").write_text(
        json.dumps(dict(violations=violations, coverage=coverage), indent=2)
    )


if __name__ == "__main__":
    verify()
