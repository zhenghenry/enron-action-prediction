"""Small exploratory probe on training mail. References are manual assistant judgments, not gold."""

import json

from model import MODEL, predict
from prepare import D
from sample import pool

# Examples selected from requests before viewing responses; primary codes set before inference.
REF = json.loads(open("tests/probe.json").read())


def main():
    rows = {row["id"]: row for row in pool()}
    out = []
    for i, ref in REF.items():
        x = rows[i]
        pred = predict(x)
        out.append(dict(id=x["id"], reference=ref, prediction=pred, match=pred == ref))
        print(i, ref, pred, flush=True)
    (D / "smoke.json").write_text(json.dumps(dict(model=MODEL, results=out), indent=2))
    print(sum(r["match"] for r in out), len(out))


if __name__ == "__main__":
    main()
