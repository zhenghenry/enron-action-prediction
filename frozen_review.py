"""Combine the development shortlist and gallery controls, then inspect frozen predictions."""

import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

from predict import load

archive = Path("data/archive")
root = archive / os.environ.get("ENRON_RUN", "frozen")
modes = ["baseline", "history", "random", "recent", "bm25"]


def prepare():
    root.mkdir(exist_ok=True)
    with ZipFile(archive / "h200-inputs.zip") as z:
        for mode in modes:
            rows = {}
            for split in ("review", "curated"):
                for line in z.read(f"{split}/{mode}.jsonl").splitlines():
                    row = json.loads(line)
                    key = row["id"]
                    if rows.setdefault(key, line) != line:
                        raise ValueError("Inconsistent input")
            (root / f"{mode}.jsonl").write_bytes(b"\n".join(rows.values()) + b"\n")
            print(mode, len(rows))


def build():
    refs = {
        r["id"]: r
        for s in ("earlier", "train")
        for r in load(archive / s / "references.jsonl")
    }
    curated = {
        r["id"]
        for s in ("earlier", "train")
        for r in load(archive / s / "curated.jsonl")
    }
    cases = {}
    for mode in modes:
        files = list(root.glob(f"predictions-{mode}-*.jsonl"))
        if not files:
            continue
        (path,) = files
        preds = {r["id"]: r for r in load(path)}
        inputs = load(root / f"{mode}.jsonl")
        if set(preds) != {x["id"] for x in inputs}:
            raise ValueError("Incomplete predictions")
        for row in inputs:
            k = row["id"]
            data = json.loads(row["messages"][1]["content"])
            history = data.pop("additional_history")
            case = cases.setdefault(
                k,
                {
                    "id": k,
                    "prompt": data,
                    "reply": refs[k]["reply"],
                    "curated": k in curated,
                    "runs": {},
                },
            )
            assert data == case["prompt"]
            case["runs"][mode] = {"history": history, "actions": preds[k]["actions"]}
        print(
            mode, len(preds), "invalid", sum(not x["actions"] for x in preds.values())
        )
    payload = json.dumps(list(cases.values())).replace("<", r"\u003c")
    (root / "comparison.html").write_text(
        Path("comparison.html.in").read_text().replace("__CASES__", payload)
    )


if __name__ == "__main__":
    prepare() if "--prepare" in sys.argv else build()
