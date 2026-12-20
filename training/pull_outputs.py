"""Copy final actions and archived Qwen outputs by draw index."""

import gzip
import json

from training.reward_version import PREFIX
from training.joint import D, remote


def pull(n):
    path = D / f"step-{n:02d}"
    assert path.is_dir()
    ids = [
        r["id"] for r in map(json.loads, (path / "rows.jsonl").open()) if "rewards" in r
    ]
    code = """import sys,json,gzip
from pathlib import Path
out={}
for f in sorted(Path("predictor").glob("out-*.json"))+sorted(Path("predictor-second").glob("out-*.json")):
    z=json.loads(f.read_text())["result"]
    if isinstance(z,dict) and len(z)>1:
        for k,v in z.items():
            if len(v)==32:out[k]=v
for f in Path("stream/results").glob("*.json"):
    k,i=f.stem.split("-")
    if i.isdigit():out.setdefault(k,[None]*32)[int(i)]=json.loads(f.read_text())
traces={p.name.split('.')[0]:json.loads(gzip.decompress(p.read_bytes())) for p in Path("stream/traces").glob("*.json.gz")}
sys.stdout.buffer.write(gzip.compress(json.dumps([out,traces]).encode(),compresslevel=1))"""
    import shlex

    data, traces = json.loads(
        gzip.decompress(
            remote(f"cd /dev/shm/{PREFIX}{n} && python3 -c " + shlex.quote(code), raw=True)
        )
    )
    keep = {k: data[k] for k in ids if k in data and all(data[k])}
    for r in map(json.loads, (path / "rows.jsonl").open()):
        if r["id"] in keep:
            assert len(keep[r["id"]]) == 32
            assert sum(v["tokens"] for v in keep[r["id"]]) == r["tokens"], (n, r["id"])
    out = path / "actions.json"
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(keep))
    temp.replace(out)
    if traces:
        archive = path / "traces.json.gz"
        tmp = archive.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(traces).encode(), compresslevel=1))
        tmp.replace(archive)
    print(n, len(keep), len(ids), flush=True)


if __name__ == "__main__":
    import sys

    for n in sys.argv[1:]:
        pull(int(n))
