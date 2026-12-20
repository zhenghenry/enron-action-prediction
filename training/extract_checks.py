"""Extract the pinned, dependency-light veRL helpers for an isolated GPU smoke test."""

import ast
import sys
from pathlib import Path

print("from enum import Enum\nimport torch\nimport numpy as np")
for module, names in [
    ("utils/megatron/router_replay_patch.py", {"RouterReplay", "RouterReplayAction"}),
    (
        "workers/rollout/utils.py",
        {
            "extract_response_topk_logprobs",
            "extract_response_topk_logprobs_with_coverage",
        },
    ),
]:
    source = (Path(sys.argv[1]) / "verl" / module).read_text()
    if module.endswith("rollout/utils.py"):
        source=source[source.index("def extract_sampled_logprobs"):source.index("def _get_rollout_targets")]
    lines = source.splitlines()
    for node in ast.parse(source).body:
        if getattr(node, "name", None) in names:
            print("\n".join(lines[node.lineno - 1 : node.end_lineno]))
