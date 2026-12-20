"""Run on the rollout host against one completed generator folder before cleanup."""

import json
import sys
from collections import Counter
from pathlib import Path


def main(folder):
    import torch
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("/dev/shm/enron-qwen/tokenizer.json")
    counts = Counter()
    for p in sorted(folder.glob("*.pt")):
        if len(p.stem) != 64:
            continue
        (row,) = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
        n = len(row["old"])
        answer = json.loads(
            tok.decode(row["tokens"][-n:].tolist(), skip_special_tokens=True)
        )
        name = "chosen" if answer else "empty"
        counts[name] += 1
        finite = row["q"][0].isfinite()
        if finite.sum() == 1:
            counts[name + "_singleton"] += 1
        if not answer:
            assert tok.decode([int(row["tokens"][-n])]) == "[]"
            if (row["q"].isfinite().sum(-1) == 1).all():
                counts["empty_all_singleton"] += 1
        if not all(j in range(24) for j in answer):
            raise ValueError("unknown candidate")
    print(json.dumps(counts))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
