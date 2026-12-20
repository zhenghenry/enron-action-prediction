"""Exchange only final responses, prompts and scalar scores with the local controller."""

import json, sys, os
from pathlib import Path


def exchange(root, data):
    queue = root / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    claims = root / "claimed"
    results = root / "results"
    for r in data["add"]:
        name = f"{r['index']:06d}-{r['id']}.json"
        if (results / (r["id"] + "-0.json")).exists():
            continue
        if (claims / name).exists() or (queue / name).exists():
            continue
        tmp = queue / (name + ".tmp")
        tmp.write_text(json.dumps(r))
        tmp.replace(queue / name)
    seen = set(data["seen"])
    out = {}
    for p in results.glob("*.json"):
        if p.stem not in seen:
            out[p.stem] = json.loads(p.read_text())
    return {
        "finished": out,
        "workers": {
            p.stem: json.loads(p.read_text()) for p in root.glob("predictor*.json")
        },
    }


if __name__ == "__main__":
    print(json.dumps(exchange(Path("stream"), json.load(sys.stdin))))
