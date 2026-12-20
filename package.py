"""Assemble portable, answer-free experiment inputs for the H200."""

import hashlib
import json
import zipfile
from pathlib import Path

from screening import OUT

GUIDE = """# Qwen inference inputs

Start with the optional 100-case review folder for a qualitative smoke test using baseline and history. This sample was selected retrospectively. Use --data curated for 415 retrospectively selected cases with blind history, or train for the broader development population. Start the local OpenAI-compatible Qwen/Qwen3.6-35B-A3B server on the GPU host, then run

    python3 predict.py --data train --limit 20 --dry-run
    python3 predict.py --data train --limit 20
    python3 predict.py --data train --modes baseline,history,recent,random,bm25

Serve Qwen3.6-35B-A3B with --reasoning-parser qwen3 --max-model-len 262144 on vLLM. Prediction uses the general-task thinking preset and retains only the final answer. Each condition uses the same IDs and the same output schema. The default endpoint is localhost port 8000. Use --port and --model if the deployment alias differs. No credentials or labels are included. Avoid exposure of raw mail in public server logs.

Baseline includes the current message and available earlier thread. History adds up to three previous messages retrieved by BM25 and reranked with MiniLM without seeing the reply. Compare lexical-only, random and recent mail separately. The cap is in characters per message and is not an exact tokenizer budget. Verify context lengths on the deployment before running the full set.

Validation covers September and October 2001. Earlier is optional historical exploration. The later period, November test inputs, and teacher-selected files remain outside this package. Prediction targets live separately on the curation machine. Bring back predictions by opaque ID. No run is part of this package.
"""


def package():
    files = {"predict.py": Path("predict.py").read_bytes(), "README.md": GUIDE.encode()}
    for split in ("earlier", "train", "validation"):
        ordered = None
        for mode in ("baseline", "history", "bm25", "recent", "random"):
            rel = split + "/" + mode + ".jsonl"
            data = (OUT / rel).read_bytes()
            rows = [json.loads(x) for x in data.splitlines()]
            ids = [r["id"] for r in rows]
            if ordered is None:
                ordered = ids
            if ids != ordered or len(set(ids)) != len(ids):
                raise ValueError("Mismatched prompt IDs")
            for row in rows:
                if set(row) != {"id", "messages"}:
                    raise ValueError("non-prompt input")
                content = json.loads(row["messages"][1]["content"])
                if set(content) != {
                    "recipient",
                    "sender",
                    "timestamp",
                    "subject",
                    "earlier_thread",
                    "incoming",
                    "decision_prompt",
                    "additional_history",
                }:
                    raise ValueError("unsafe input fields")
                if content["decision_prompt"] not in content["incoming"]:
                    raise ValueError("question provenance")
                if mode == "baseline" and content["additional_history"]:
                    raise ValueError("baseline has additional context")
            files[rel] = data
    curated_ids = [
        json.loads(line)["id"]
        for split in ("earlier", "train")
        for line in (OUT / split / "curated.jsonl").read_text().splitlines()
    ]
    review_ids = [
        json.loads(line)["id"]
        for line in (OUT / "review.jsonl").read_text().splitlines()
    ]
    for mode in ("baseline", "history", "bm25", "recent", "random"):
        source = {
            json.loads(line)["id"]: line
            for split in ("earlier", "train")
            for line in files[split + "/" + mode + ".jsonl"].splitlines()
        }
        files["review/" + mode + ".jsonl"] = (
            b"\n".join(source[i] for i in review_ids) + b"\n"
        )
        files["curated/" + mode + ".jsonl"] = (
            b"\n".join(source[i] for i in curated_ids) + b"\n"
        )
    sha = {k: hashlib.sha256(b).hexdigest() for k, b in files.items()}
    files["sha256.json"] = json.dumps(sha, indent=2).encode()
    with zipfile.ZipFile(
        OUT / "h200-inputs.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for k, b in files.items():
            z.writestr(k, b)
    print("Packaged", len(files), "files")


if __name__ == "__main__":
    package()
