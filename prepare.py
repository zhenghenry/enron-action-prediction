"""Rebuild from pinned Parquet. One canonical record, many source copies."""

import hashlib
import json
import urllib.request
from pathlib import Path

import duckdb

D = Path("data")
REV = "cfc06c758093d90993abce1a43668fb7357258a6"


def connect():
    db = duckdb.connect()
    db.execute(
        "SET TimeZone='UTC'; SET threads=4; SET memory_limit='3GB'; SET temp_directory='data/tmp'"
    )
    return db


def prepare():
    (D / "raw").mkdir(exist_ok=True, parents=True)
    manifest = {"revision": REV, "sha256": {}}
    for i in range(3):
        path = D / "raw" / f"{i}.parquet"
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/corbt/enron-emails/resolve/{REV}/data/train-0000{i}-of-00003.parquet",
                tmp,
            )
            tmp.replace(path)
        manifest["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    db = connect()
    q = db.execute
    q(r"""
    create view raw as select *,lower(trim("from")) sender,split_part(file_name,'/',1) box,
    split_part(file_name,'/',2) folder,
    sha256(to_json([lower(trim("from")),epoch_us(date)::varchar,lower(trim(subject)),trim(replace(body,chr(13),''))])) mid
    from 'data/raw/*.parquet';
    copy (select mid,message_id,file_name,box,folder,date,sender,"to",cc,bcc from raw)
    to 'data/copies.parquet';
    create view copies as from 'data/copies.parquet';
    """)
    # Calibrate employee aliases only on sent folders before validation.
    q("""
    copy (with counts as (
        select box,sender,count(distinct mid) n from copies
        where folder in ('sent','sent_items','_sent_mail') and date<'2001-09-01'
        and sender like '%@enron.com' group by all),
    ranks as (select *,sum(n) over(partition by box) total,count(*) over(partition by sender) owners from counts)
    select *, n>=5 and n>=0.05*total and owners=1
    and split_part(box,'-',1)=split_part(split_part(sender,'@',1),'.',-1) as trusted from ranks)
    to 'data/identities.parquet';
    copy (select mid,date,sender,subject,body from raw
    qualify row_number() over(partition by mid order by file_name,message_id)=1)
    to 'data/messages.parquet';
    """)
    q("""
    create view ids as select * from 'data/identities.parquet' where trusted;
    copy (with addr as (
    select mid,message_id,unnest([sender]) as email,'sender' as kind from copies
    union all select mid,message_id,unnest("to"),'to' from copies
    union all select mid,message_id,unnest(cc),'cc' from copies
    union all select mid,message_id,unnest(bcc),'bcc' from copies),
    membership as (select mid,box from copies group by all)
    select mid,ids.box employee,kind,ids.sender address,list(distinct message_id order by message_id) sources,
    bool_or(membership.box is not null) own_copy
    from addr join ids on lower(trim(email))=ids.sender left join membership using(mid,box)
    group by all) to 'data/participants.parquet';
    """)
    for name, sql in {
        "source": "select count(*), count(distinct box), count(distinct message_id) from copies",
        "unique_messages": "select count(*) from 'data/messages.parquet'",
        "employees": "select count(distinct box),count(*) from ids",
        "monthly": """select strftime(date,'%Y-%m'),count(*) from 'data/messages.parquet'
        where date>='2000-09-02' and date<'2001-12-08' group by 1 order by 1""",
        "coverage": """select employee,count(distinct mid),count(distinct mid) filter(where own_copy)
        from 'data/participants.parquet' group by 1 order by 1""",
    }.items():
        manifest[name] = q(sql).fetchall()
    (D / "profile.json").write_text(json.dumps(manifest, indent=2))
    print({k: v for k, v in manifest.items() if k not in ("coverage", "sha256")})


if __name__ == "__main__":
    prepare()
