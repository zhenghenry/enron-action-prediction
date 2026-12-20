"""Offline annotation viewer. Labels and evidence are for review only."""

import json
import random
from pathlib import Path

from glm_review import DEST, read

folder = DEST / "development"
items = {r["id"]: r for r in read(folder / "rows.jsonl")}
cases = []
for r in read(folder / "references.jsonl"):
    source = items[r["id"]]
    cases.append(dict(**r, **source["situation"], pool_size=len(source["pool"])))
random.Random(42).shuffle(cases)
for i, c in enumerate(cases):
    c["audit_sample"] = i < 500
(DEST / "review.html").write_text(
    Path("glm_view.html.in")
    .read_text()
    .replace("__CASES__", json.dumps(cases).replace("<", r"\u003c"))
)
